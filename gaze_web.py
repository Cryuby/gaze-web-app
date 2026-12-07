# -*- coding: utf-8 -*-
"""
Browser UI for the Gaze Analysis Tool -- cloud-hosted version (Streamlit Community
Cloud). This is the same run_analysis() pipeline as the local desktop version, but
deployed so anyone with the link can use it with no install. Uploaded video + gaze
CSVs ARE sent to this server to run the analysis (unlike the local version, which
never leaves the clinician's own computer) -- see the in-app notice below.
"""
import os
import sys
import tempfile
from pathlib import Path

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE / "gaze_tool"))

import streamlit as st

# Streamlit Cloud secrets (set in the app's dashboard, never committed to the repo)
# aren't OS env vars by default -- bridge it so scene_description._load_api_key()
# (which checks TWELVELABS_API_KEY) picks it up unchanged, same as the local version.
try:
    if "TWELVELABS_API_KEY" in st.secrets:
        os.environ["TWELVELABS_API_KEY"] = st.secrets["TWELVELABS_API_KEY"]
except Exception:
    pass

import hashlib

from analyze import run_analysis
from gaze_matching import SCENE_DIR, VR_PHASE_DIR, load_box_table, load_gaze
from stream import run_stream_analysis, resolve_source

UPLOAD_DIR = Path(tempfile.gettempdir()) / "gaze_tool_uploads"
UPLOAD_DIR.mkdir(exist_ok=True)


def save_upload(uploaded_file):
    """Writes an st.file_uploader result to a real path on disk (run_analysis needs a
    path, not an in-memory buffer) -- keyed by name+size so re-running doesn't rewrite
    a multi-GB video on every widget interaction."""
    if uploaded_file is None:
        return None
    dest = UPLOAD_DIR / f"{uploaded_file.size}_{uploaded_file.name}"
    if not dest.exists():
        with st.spinner(f"Saving {uploaded_file.name}..."):
            dest.write_bytes(uploaded_file.getvalue())
    return dest


def fetch_video_url(url):
    """Downloads a saved (VOD) video URL -- a YouTube link or a direct video URL -- to a
    local file, keyed by a hash of the URL so re-running an instruction doesn't re-download.
    A local file (not a streamed URL) is what the rest of this pipeline expects anyway, and
    a raw stream URL can expire mid-analysis for a long video.

    Resolves the direct URL via stream.resolve_source (same path the live preview uses) and
    streams it to disk with requests, instead of yt-dlp's own downloader -- on Streamlit
    Cloud's IP, yt-dlp's downloader got an HTTPError (403) actually fetching YouTube video
    bytes, while opening the same resolved URL directly (as cv2 does for the live preview)
    worked fine."""
    import requests
    key = hashlib.sha1(url.encode()).hexdigest()[:16]
    existing = list(UPLOAD_DIR.glob(f"url_{key}.*"))
    if existing:
        return existing[0]
    with st.spinner("Downloading video from URL..."):
        direct_url = resolve_source(url)
        dest = UPLOAD_DIR / f"url_{key}.mp4"
        with requests.get(direct_url, stream=True, timeout=30) as r:
            r.raise_for_status()
            with open(dest, "wb") as f:
                for chunk in r.iter_content(chunk_size=1 << 20):
                    f.write(chunk)
    return dest

PARTICIPANTS = {
    "Participant 1 (ASD group)": VR_PHASE_DIR / "1" / "Participant 1 Eye tracking data.csv",
    "Participant 21 (comparison group)": VR_PHASE_DIR / "eyegaze_2026-04-27_13-19-47-398.csv",
}
EXAMPLE_INSTRUCTION = "what percent of time did they look at people, give me a heatmap, and when did they look at people"


@st.cache_resource(show_spinner="Loading known scenes (first time only -- this reads from Google Drive and can take a minute)...")
def available_scenes():
    """[] if our bundled project data isn't present on this machine (e.g. someone only
    copied the code) -- that just means "known example" mode is unavailable, not a
    crash; "upload your own files" mode doesn't need this data at all."""
    try:
        boxes = load_box_table()
        return sorted(boxes["scene"].unique())
    except Exception:
        return []


TAG_COLORS = {"blue": ("#E1F3FE", "#1F6C9F"), "green": ("#EDF3EC", "#346538"), "yellow": ("#FBF3DB", "#956400")}


def tag(label, color):
    bg, fg = TAG_COLORS[color]
    return (f'<span style="background:{bg};color:{fg};padding:2px 9px;border-radius:9999px;'
            f'font-size:0.68rem;font-weight:600;letter-spacing:0.05em;text-transform:uppercase;">{label}</span>')


def render_result(r):
    # "source" (open_vocab/closed_vocab) is an internal implementation detail -- useful in
    # the downloadable JSON, not in the clinician-facing screen, so it's deliberately left
    # out of every st.metric/caption below.
    kind = r.get("kind")
    if kind == "scene_summary":
        with st.container(border=True):
            st.markdown(f'{tag("Scene", "blue")} &nbsp; **What happened**', unsafe_allow_html=True)
            if r.get("scene_description"):
                st.write(r["scene_description"])
            else:
                st.caption("Scene description unavailable (TwelveLabs API key not configured on this machine).")
            st.markdown(f'{tag("Gaze", "green")} &nbsp; **Where they looked**', unsafe_allow_html=True)
            st.write(r["gaze_summary"])
    elif kind == "heatmap":
        if "output_png" in r:
            st.image(r["output_png"], caption="Gaze heatmap")
        else:
            st.warning(r.get("message", "Could not render heatmap."))
    elif kind == "proportion":
        st.metric(f"Gaze time on '{r['target']}'", f"{r['pct']:.1f}%", help=f"based on {r['n_samples']} gaze samples")
    elif kind == "episodes":
        c1, c2, c3 = st.columns(3)
        c1.metric("Episodes", r["n_episodes"])
        c2.metric("Per minute", f"{r['episodes_per_min']:.1f}")
        c3.metric("Mean duration", f"{r['mean_duration_s']:.2f}s")
        st.caption(f"Looking at '{r['target']}', mean gap between episodes {r['mean_gap_s']:.2f}s")
    elif kind == "timestamps":
        if r.get("moments"):
            st.write(f"{len(r['moments'])} moments looking at '{r['target']}'")
            st.dataframe(r["moments"], width="stretch", hide_index=True)
            if r.get("n_filtered_as_noise"):
                st.caption(f"({r['n_filtered_as_noise']} briefer glances omitted as likely tracking noise)")
        else:
            st.warning(f"Never looked at '{r['target']}' in this scene.")
    elif kind == "latency":
        if r.get("n_hits", 0) == 0:
            st.warning(f"Never oriented to '{r['target']}' in this scene.")
        else:
            st.metric(f"Time to first look at '{r['target']}'", f"{r['mean_latency_s']:.2f}s",
                      help=f"hit rate {r['hit_rate']*100:.0f}%")
    elif kind == "unsupported":
        st.warning(r["message"])
    else:
        st.info(r.get("message", str(r)))


st.set_page_config(page_title="Gaze Analysis Tool", page_icon="👁️", layout="wide")

# Warm-monochrome, editorial-minimal pass: flat 1px borders instead of shadows, a serif
# display face for the title only, muted pastel tags instead of emoji, restrained charcoal
# CTA. `stVerticalBlockBorderWrapper` is Streamlit's internal testid for
# st.container(border=True); if a future Streamlit version renames it this rule just stops
# applying (containers still render fine, plain-bordered).
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Newsreader:ital,wght@0,500;0,600;1,500&display=swap');

.stApp { background: #FBFBFA; }
.block-container { max-width: 760px; padding-top: 2.4rem; }
[data-testid="stAppViewContainer"] h1 {
    font-family: 'Newsreader', serif;
    font-weight: 600;
    letter-spacing: -0.02em;
    color: #2F3437;
}
[data-testid="stVerticalBlockBorderWrapper"] {
    background: #FFFFFF;
    border: 1px solid #EAEAEA;
    border-radius: 10px !important;
    box-shadow: none !important;
}
.app-subtitle { color: #787774; font-size: 1rem; margin-top: -0.6rem; margin-bottom: 1.1rem; }
.step-heading {
    display: flex; align-items: center; gap: 0.55rem;
    font-size: 1.02rem; font-weight: 600; color: #2F3437; margin: 0.2rem 0 0.9rem 0;
}
.step-heading .num {
    display: inline-flex; align-items: center; justify-content: center;
    width: 1.5rem; height: 1.5rem; border-radius: 50%;
    background: #2F3437; color: #FBFBFA; font-size: 0.8rem; font-weight: 700; flex-shrink: 0;
}
.privacy-note {
    background: #FBF3DB; border: 1px solid #EDE0B0; border-radius: 10px;
    padding: 0.7rem 1rem; font-size: 0.85rem; color: #6b5a20; margin-bottom: 1.3rem;
}
div[data-testid="stButton"] button[kind="primary"] {
    background: #2F3437; border: none; border-radius: 6px; box-shadow: none;
}
div[data-testid="stButton"] button[kind="primary"]:hover { background: #111111; }
</style>
""", unsafe_allow_html=True)

st.title("Gaze Analysis Tool")
st.markdown('<p class="app-subtitle">Upload a scene video and eye-tracking data, describe what '
            'you want to know in plain language, and get results back -- no install required.</p>',
            unsafe_allow_html=True)
st.markdown(
    f'<div class="privacy-note">{tag("Prototype", "yellow")} &nbsp; Hosted online -- your video and '
    'gaze file are sent to this server to run the analysis (not kept local like the desktop version). '
    'Only use de-identified data, or data already cleared for this kind of processing.</div>',
    unsafe_allow_html=True,
)

scenes = available_scenes()
has_known_data = bool(scenes)

# Single-column, top-to-bottom flow instead of a left/right split: this is a linear
# wizard (upload -> describe -> run -> read result), not a dashboard with two things to
# watch at once, so a left/right split just left the result side empty during setup and
# squeezed the instruction chips into a column too narrow for their own labels.
with st.container(border=True):
    st.markdown('<div class="step-heading"><span class="num">1</span>Choose what to analyze</div>',
                unsafe_allow_html=True)
    source_modes = ["Use a known example", "Upload your own files", "Video URL (saved)"] if has_known_data \
        else ["Upload your own files", "Video URL (saved)"]
    if not has_known_data:
        st.caption("No bundled example data found on this machine -- upload your own video + gaze CSV below.")
    source_mode = st.radio("Video + gaze data source", source_modes,
                            horizontal=True, label_visibility="collapsed")

    video_path, gaze_path, scene = None, None, None
    if source_mode == "Use a known example":
        participant_label = st.selectbox("Participant", list(PARTICIPANTS.keys()))
        scene = st.selectbox("Scene", scenes, index=scenes.index("2.1.C") if "2.1.C" in scenes else 0)
        video_path, gaze_path = SCENE_DIR / f"{scene}.mp4", PARTICIPANTS[participant_label]
    elif source_mode == "Video URL (saved)":
        video_url = st.text_input("Video URL", placeholder="YouTube link or a direct video URL")
        gaze_upload = st.file_uploader("Gaze CSV", type=["csv"])
        if video_url:
            video_path = fetch_video_url(video_url)
            if video_path is None:
                st.error("Couldn't download that URL -- check the link and try again.")
        if gaze_upload is not None:
            gaze_path = save_upload(gaze_upload)
            detected_scenes = sorted(load_gaze(gaze_path)["scene"].dropna().unique())
            if detected_scenes:
                scene = st.selectbox("Scene (detected from your gaze file)", detected_scenes)
            else:
                st.warning("Couldn't detect a scene name in this gaze file's 'filename' column.")
    else:
        upload_cols = st.columns(2)
        video_upload = upload_cols[0].file_uploader("Scene video", type=["mp4", "mov", "avi", "mkv"])
        gaze_upload = upload_cols[1].file_uploader("Gaze CSV", type=["csv"])
        if video_upload is not None:
            video_path = save_upload(video_upload)
        if gaze_upload is not None:
            gaze_path = save_upload(gaze_upload)
            detected_scenes = sorted(load_gaze(gaze_path)["scene"].dropna().unique())
            if detected_scenes:
                scene = st.selectbox("Scene (detected from your gaze file)", detected_scenes)
            else:
                st.warning("Couldn't detect a scene name in this gaze file's 'filename' column.")

st.write("")

with st.container(border=True):
    st.markdown('<div class="step-heading"><span class="num">2</span>What do you want to know?</div>',
                unsafe_allow_html=True)

    if "instruction_text" not in st.session_state:
        st.session_state.instruction_text = EXAMPLE_INSTRUCTION
    st.caption("Try an example, or write your own below:")
    chip_cols = st.columns(3)
    for col, (label, text) in zip(chip_cols, [
        ("% looking at people", "what percent of time did they look at people"),
        ("Heatmap of gaze", "give me a heatmap of where they looked"),
        ("When they looked", "when did they look at the table, give me timestamps"),
    ]):
        if col.button(label, width="stretch", key=f"chip_{label}"):
            st.session_state.instruction_text = text

    instruction = st.text_area("Instruction", key="instruction_text", height=90,
                                help="Say what to pay attention to (e.g. 'look at the window') and what "
                                     "output you want (percent, heatmap, how many times, how fast).")
    ready = video_path is not None and gaze_path is not None and scene is not None
    run_clicked = st.button("Run analysis", type="primary", width="stretch", disabled=not ready)
    if not ready and source_mode != "Use a known example":
        st.caption("Provide both a video and a gaze CSV to continue.")

st.write("")
st.subheader("Result")
if run_clicked:
    with st.spinner("Analyzing..."):
        results = run_analysis(str(video_path), str(gaze_path), scene, instruction)
    if "error" in results:
        st.error(results["error"])
    else:
        for r in results["results"]:
            render_result(r)
        # output_json is a path on the server's own disk -- useless to the clinician as
        # text, so offer its contents as an actual download instead of just naming it.
        with open(results["output_json"], "rb") as f:
            st.download_button("Download full result (JSON)", f.read(),
                                file_name=Path(results["output_json"]).name, mime="application/json")
else:
    st.info("Upload a video and gaze file, describe what you want to know, and click **Run analysis**.")

st.write("")
with st.container(border=True):
    st.markdown(f'{tag("Experimental", "yellow")} &nbsp; **Live stream preview**', unsafe_allow_html=True)
    st.caption("Points a live video source (a YouTube live stream, or any direct video URL) at the same "
               "detection pipeline in real time. There's no live eye-tracker connected yet, so gaze here "
               "is a synthetic fixation/saccade walk -- this proves the live video + detection path works, "
               "not a real gaze result.")
    live_url = st.text_input("Live stream URL", key="live_url",
                              placeholder="YouTube live URL or a direct stream URL")
    live_instruction = st.text_input("What to look for", key="live_instruction",
                                      placeholder="e.g. how many times did they look at a person")
    live_duration = st.slider("Preview duration (seconds)", 5, 60, 20)
    if st.button("Start live preview", disabled=not (live_url and live_instruction)):
        placeholder = st.empty()

        def on_update(t_s, text):
            placeholder.text(text)

        with st.spinner("Running live preview..."):
            run_stream_analysis(live_url, "live_preview", live_instruction, duration_s=live_duration,
                                 fps_stride_s=1.0, realtime=True, on_update=on_update)

    # ponytail: temporary diagnostic to pin down why cv2.VideoCapture can't open a remote URL
    # on this host -- remove once the root cause is found and fixed.
    if st.button("Diagnose video networking"):
        import cv2, requests
        test_url = "https://www.w3schools.com/html/mov_bbb.mp4"
        st.text("cv2 build info (FFMPEG section):")
        build_info = cv2.getBuildInformation()
        ffmpeg_lines = [l for l in build_info.splitlines() if "FFMPEG" in l or "GStreamer" in l]
        st.code("\n".join(ffmpeg_lines) or "(no FFMPEG/GStreamer lines found)")

        st.text(f"requests.get({test_url}, stream=True):")
        try:
            r = requests.get(test_url, stream=True, timeout=10)
            chunk = next(r.iter_content(chunk_size=1024))
            st.code(f"status={r.status_code} first_chunk_bytes={len(chunk)}")
        except Exception as e:
            st.code(f"FAILED: {type(e).__name__}: {e}")

        st.text(f"cv2.VideoCapture({test_url}) default backend:")
        cap = cv2.VideoCapture(test_url)
        st.code(f"isOpened={cap.isOpened()}")
        cap.release()

        st.text(f"cv2.VideoCapture({test_url}, cv2.CAP_FFMPEG) explicit backend:")
        cap2 = cv2.VideoCapture(test_url, cv2.CAP_FFMPEG)
        st.code(f"isOpened={cap2.isOpened()}")
        cap2.release()

        UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36"
        st.text(f"requests.get with a browser User-Agent header:")
        try:
            r = requests.get(test_url, stream=True, timeout=10, headers={"User-Agent": UA})
            chunk = next(r.iter_content(chunk_size=1024))
            st.code(f"status={r.status_code} first_chunk_bytes={len(chunk)}")
        except Exception as e:
            st.code(f"FAILED: {type(e).__name__}: {e}")

        st.text("cv2.VideoCapture with OPENCV_FFMPEG_CAPTURE_OPTIONS User-Agent header:")
        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = f"headers;User-Agent: {UA}\r\n"
        cap3 = cv2.VideoCapture(test_url, cv2.CAP_FFMPEG)
        st.code(f"isOpened={cap3.isOpened()}")
        cap3.release()
        del os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"]
