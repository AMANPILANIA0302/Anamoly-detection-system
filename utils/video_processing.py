"""OpenCV video helpers. Frame sampling is a faithful port of notebook cell 8 (iter_sampled_frames)."""
from __future__ import annotations
import hashlib
from pathlib import Path
import cv2
import numpy as np
import config as C


class VideoError(Exception):
    """Raised for unreadable / unsupported / too-long videos (message is user-presentable)."""


def sha1_of_bytes(b: bytes) -> str:
    return hashlib.sha1(b).hexdigest()


def probe_video(path) -> dict:
    p = Path(path)
    if p.suffix.lower() not in C.ALLOWED_EXTS:
        raise VideoError(f"Unsupported format '{p.suffix}'. Allowed: {', '.join(sorted(C.ALLOWED_EXTS))}.")
    if not p.exists() or p.stat().st_size == 0:
        raise VideoError("The file is missing or empty.")
    cap = cv2.VideoCapture(str(p))
    try:
        if not cap.isOpened():
            raise VideoError("OpenCV could not open this file (corrupt or unsupported codec).")
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0); n = float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        ok, _ = cap.read()
        if not ok:
            raise VideoError("The first frame could not be decoded; the video appears to be corrupt.")
    finally:
        cap.release()
    if not (fps > 0) or not np.isfinite(fps):
        raise VideoError("The video reports an invalid frame rate (0 FPS).")
    if n < 1:
        raise VideoError("The video reports zero frames.")
    dur = n / fps
    if dur > C.MAX_VIDEO_MINUTES * 60:
        raise VideoError(f"Video is {dur/60:.1f} min; the configured limit is {C.MAX_VIDEO_MINUTES:g} min (env VD_MAX_MINUTES).")
    return dict(path=str(p), filename=p.name, size_bytes=p.stat().st_size, fps=fps, frame_count=int(n), width=w, height=h, duration=dur)


def iter_sampled_frames(path, fps, native_fps=None):
    """Yield (k, native_idx, timestamp_s, RGB uint8 frame); identical to the notebook generator."""
    cap = cv2.VideoCapture(str(path))
    nfps = native_fps or cap.get(cv2.CAP_PROP_FPS) or 30.0
    i, k = 0, 0
    next_idx = round(k / fps * nfps)
    try:
        while True:
            if not cap.grab():
                break
            if next_idx == i:
                ok, frame = cap.retrieve()
                if not ok:
                    break
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                while next_idx == i:
                    yield k, i, k / fps, rgb
                    k += 1
                    next_idx = round(k / fps * nfps)
            i += 1
    finally:
        cap.release()


def read_native_frames(path, wanted):
    """{native_idx: RGB frame} for requested native indices (sequential decode, as in the notebook)."""
    wanted = sorted(set(int(w) for w in wanted)); out = {}
    if not wanted:
        return out
    cap = cv2.VideoCapture(str(path)); i = 0; j = 0
    try:
        while j < len(wanted) and cap.grab():
            if i == wanted[j]:
                ok, fr = cap.retrieve()
                if ok:
                    out[i] = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
                j += 1
            i += 1
    finally:
        cap.release()
    return out
