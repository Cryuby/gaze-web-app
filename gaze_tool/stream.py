# -*- coding: utf-8 -*-
"""
Live/streaming front-end for the batch analyze.py pipeline -- feeds frames from a
live-paced video source (a local file replayed at its real fps, or a YouTube/live URL
resolved via yt-dlp) through the same detection + gaze-matching + metrics code used for
recorded sessions, one frame at a time, so that pipeline is proven out end-to-end before a
real VR headset ever supplies a live video+gaze feed.

No real eye-tracker is attached yet, so gaze is synthetic (see synthetic_gaze_point): a
fixation/saccade random walk, not a real gaze model. Swap its caller for a real live gaze
feed once one exists -- detection, matching, and metrics are unchanged either way.

Example:
    python stream.py --source "https://www.youtube.com/watch?v=..." --scene demo \
      --instruction "what percent of time did they look at a person" --duration 30
    python stream.py --source "/path/to/local_video.mp4" --scene demo \
      --instruction "how many times did they look at a chair" --duration 30
"""
import random
import sys
import tempfile
import time
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from gaze_matching import VIDEO_W, VIDEO_H, build_index
from grounding import load_yolo_world, detect_frame
from instruction import parse_instruction
from metrics import target_proportion, extract_episodes, episode_summary

# Many hosts 403 the default python-requests/ffmpeg User-Agent as basic bot defense (confirmed
# via live testing on the deployed app: a plain request got 403, the same request with this
# header got 200).
BROWSER_UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
              "(KHTML, like Gecko) Chrome/120.0 Safari/537.36")


def resolve_source(source, cookiefile=None):
    """Local file path as-is; otherwise resolve via yt-dlp to a single, cv2-readable stream
    URL -- works the same way for a plain YouTube upload or an actual live stream.

    Most YouTube videos no longer have a single muxed audio+video format (only separate
    DASH video-only/audio-only streams) -- "best" would need an actual ffmpeg download+merge,
    not a URL cv2 can stream directly. We only need the pixels for detection, so a
    video-only stream is enough; prefer a direct https URL over an HLS (m3u8) manifest for
    the most reliable cv2 playback.

    cookiefile (a Netscape-format cookies.txt path), if given, is passed to yt-dlp so the
    resolve request looks like a logged-in browser -- YouTube's bot-detection on hosts like
    Streamlit Cloud's datacenter IPs is harsher for anonymous requests than for cookied ones."""
    if Path(source).exists():
        return str(source)
    import yt_dlp
    fmt = "bestvideo[protocol^=https]/bestvideo/best[protocol^=https]/best"
    opts = {"format": fmt, "quiet": True}
    if cookiefile:
        opts["cookiefile"] = cookiefile
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(source, download=False)
        return info["url"]


def _download_prefix(url, max_download_s):
    """Downloads up to max_download_s worth of wall-clock download time from url (with a
    browser User-Agent, since the default one gets 403'd) to a local temp file, and returns
    its path. cv2.VideoCapture can't open a remote URL directly in some hosting environments
    (confirmed: it fails even with the same User-Agent that fixes a plain `requests` call) --
    but it opens a local file fine, so download first and read that instead."""
    import requests
    tmp = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
    t0 = time.monotonic()
    with requests.get(url, stream=True, timeout=30, headers={"User-Agent": BROWSER_UA}) as r:
        r.raise_for_status()
        for chunk in r.iter_content(chunk_size=1 << 20):
            tmp.write(chunk)
            if max_download_s and time.monotonic() - t0 > max_download_s:
                break
    tmp.close()
    return tmp.name


def iter_frames(source, fps_stride_s=1.0, realtime=True, max_width=1280, max_download_s=None,
                 cookiefile=None):
    """Yields (frame_id, t_s, frame) sampled every fps_stride_s. When realtime, paces
    playback to wall-clock time instead of reading as fast as possible -- the point is to
    prove detection can keep up with how fast frames actually arrive from a live feed (if
    detection is slower than realtime, there's nothing to wait for -- it just falls behind).

    Frames wider than max_width are downscaled before being handed to the caller, same
    reasoning as scene_description.prepare_video_for_analysis: YOLO-World on a raw
    5760x2880 VR frame takes ~2s, far slower than any real playback rate, while a
    downscaled frame is the only way detection can plausibly keep pace live.

    A plain integer source (e.g. "0") is a local capture device index instead of a URL/file --
    this is the actual plug-in point for a real VR headset: no headset we found exposes video
    over a documented streaming API, but every one of them can be screen-cast or HDMI-captured
    into a regular OS video device (an OBS Virtual Camera, a USB HDMI capture card, Meta Quest
    Developer Hub's cast window captured the same way) -- which cv2 opens exactly like a
    webcam. Only works when this runs on the same machine the device is plugged into, i.e. the
    clinician's local desktop run, not the hosted Streamlit Cloud version."""
    import cv2
    if str(source).isdigit():
        local_path = int(source)
    else:
        resolved = resolve_source(source, cookiefile)
        local_path = resolved
        if not Path(source).exists():
            local_path = _download_prefix(resolved, max_download_s)
    cap = cv2.VideoCapture(local_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source (cv2.VideoCapture failed to open): {local_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, round(fps * fps_stride_s))
    # cap.grab() (decode-free skip) was tried here to avoid decoding every intermediate
    # frame, but measured SLOWER than plain cap.read() against this Drive-mounted file --
    # sequential reads benefit from read-ahead that random-access grab() doesn't get on a
    # cloud-synced path. A true live feed has no frames to skip anyway (they arrive in
    # real time regardless), so reading every frame is the right model either way.
    t0 = time.monotonic()
    frame_id = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_id % step == 0:
            h, w = frame.shape[:2]
            if max_width and w > max_width:
                frame = cv2.resize(frame, (max_width, round(h * max_width / w)))
            t_s = frame_id / fps
            if realtime:
                wait = t0 + t_s - time.monotonic()
                if wait > 0:
                    time.sleep(wait)
            yield frame_id, t_s, frame
        frame_id += 1
    cap.release()


def synthetic_gaze_point(rng, state):
    """One fixation-walk step in normalized [0,1] frame coords. Holds near the current point
    for a random fixation length, then saccades to a new random point -- loosely mimics real
    eye-tracking's fixation/saccade pattern well enough to exercise episode/latency logic,
    without claiming to model real gaze behavior.
    # ponytail: uniform-random fixation target, not a real saliency/gaze model -- good enough
    # for a pipeline smoke test; replace the caller once real live gaze exists."""
    if state["hold_until"] <= state["t"]:
        state["x"], state["y"] = rng.uniform(0, 1), rng.uniform(0, 1)
        state["hold_until"] = state["t"] + rng.uniform(0.4, 1.5)
    return state["x"], state["y"]


def run_stream_analysis(source, scene, instruction, duration_s=30, fps_stride_s=1.0,
                         realtime=True, seed=None, on_update=None, cookiefile=None):
    """Live PoC: paces a video source frame-by-frame, runs YOLO-World detection plus a
    synthetic gaze point per processed frame, and reports the running metric after every
    frame -- the same detection/matching/metrics code analyze.py uses for a recorded
    session, just fed one frame at a time. An arbitrary `scene` has no pre-computed box
    table, so this is always the open-vocab path (see grounding.resolve_target).

    on_update(t_s, text), if given, is called once per processed frame with the combined
    status line instead of printing to stdout -- lets a caller like a Streamlit page show
    the same live updates the CLI prints, without duplicating this loop."""
    if on_update is None:
        on_update = lambda t_s, text: print(text)

    intents = [i for i in parse_instruction(instruction) if i.kind != "unsupported"]
    target_phrase = next((i.target_phrase for i in intents if i.target_phrase), None)
    if target_phrase is None:
        on_update(0.0, "Couldn't find a target object in the instruction -- try 'look at <object>'.")
        return

    model = load_yolo_world(target_phrase)
    rng = random.Random(seed)
    gaze_state = {"t": 0.0, "x": 0.5, "y": 0.5, "hold_until": -1.0}
    box_rows, gaze_rows = [], []
    t_start = datetime.now()
    scale_x = scale_y = None

    for frame_id, t_s, frame in iter_frames(source, fps_stride_s, realtime,
                                             max_download_s=duration_s + 5, cookiefile=cookiefile):
        if t_s > duration_s:
            break
        if scale_x is None:
            frame_h, frame_w = frame.shape[:2]
            scale_x, scale_y = VIDEO_W / frame_w, VIDEO_H / frame_h

        gaze_state["t"] = t_s
        box_rows.extend(detect_frame(model, frame, scene, frame_id, target_phrase, scale_x, scale_y))
        gx, gy = synthetic_gaze_point(rng, gaze_state)
        gaze_rows.append(dict(ts=t_start + timedelta(seconds=t_s), scene=scene,
                               currentFrame=frame_id, FrameX=gx, FrameY=gy))

        boxes = pd.DataFrame(box_rows, columns=["scene", "frame_id", "box_x1", "box_y1",
                                                 "box_x2", "box_y2", "box_confidence", "box_class"])
        frame_index, by_frame = build_index(boxes)
        gdf = pd.DataFrame(gaze_rows)
        lines = [f"t={t_s:5.1f}s"]
        for intent in intents:
            if intent.kind == "proportion":
                r = target_proportion(gdf, by_frame, frame_index, {target_phrase})
                lines.append(f"{r['pct']:5.1f}% on '{target_phrase}' so far (n={r['n_samples']})")
            elif intent.kind in ("episodes", "timestamps"):
                eps = extract_episodes(gdf, by_frame, frame_index, {target_phrase})
                s = episode_summary(gdf, eps)
                lines.append(f"{s['n_episodes']} episodes on '{target_phrase}' so far")
        on_update(t_s, "  ".join(lines))

    on_update(duration_s, "Done.")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True,
                     help="Local video file path, a YouTube/direct video URL, or a local "
                          "capture device index (e.g. 0) for a live headset feed")
    ap.add_argument("--scene", required=True, help="Arbitrary scene label for this run")
    ap.add_argument("--instruction", required=True)
    ap.add_argument("--duration", type=float, default=30.0, help="Seconds to run before stopping")
    ap.add_argument("--fps-stride", type=float, default=1.0)
    ap.add_argument("--no-realtime", action="store_true",
                     help="Process as fast as possible instead of pacing to wall-clock time")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--cookies", help="Netscape-format cookies.txt for yt-dlp (helps with YouTube bot checks)")
    args = ap.parse_args()
    run_stream_analysis(args.source, args.scene, args.instruction, args.duration,
                         args.fps_stride, not args.no_realtime, args.seed, cookiefile=args.cookies)
