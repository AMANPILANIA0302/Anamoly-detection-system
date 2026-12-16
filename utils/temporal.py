"""Pure-numpy windowing and post-processing, ported from notebook cells 8, 12, 21, 23 (no torch needed)."""
from __future__ import annotations
import math
import numpy as np
import config as C


def window_starts(n, window, stride):
    if n <= window:
        return [0]
    starts = list(range(0, n - window + 1, stride))
    if starts[-1] + window < n:
        starts.append(n - window)
    return starts


def make_window_index(n, window, stride):
    starts = np.array(window_starts(n, window, stride))
    idx = starts[:, None] + np.arange(window)[None]
    valid = idx < n
    return starts, np.minimum(idx, n - 1), valid


def window_scores_to_frame_scores(win_scores, starts, window, n):
    add = np.zeros(n + 1); cnt = np.zeros(n + 1)
    for s, p in zip(starts, win_scores):
        e = min(s + window, n); add[s] += p; add[e] -= p; cnt[s] += 1; cnt[e] -= 1
    cnt = np.cumsum(cnt)[:n]; tot = np.cumsum(add)[:n]
    return tot / np.maximum(cnt, 1)


def smooth_scores(s, fps, smooth_sec=C.SMOOTH_SEC):
    k = max(1, int(round(smooth_sec * fps))); k += (k % 2 == 0); pad = k // 2
    return np.convolve(np.pad(s, (pad, pad), mode="edge"), np.ones(k) / k, mode="valid")


def mask_runs(mask):
    runs, i, n = [], 0, len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j + 1 < n and mask[j + 1]:
                j += 1
            runs.append([i, j]); i = j + 1
        else:
            i += 1
    return runs


def form_interval_runs(frame_scores, fps, thr, gate_ok=True):
    """Merged runs [a,b] (sampled-frame indices, inclusive). Same logic as notebook form_intervals."""
    if not gate_ok:
        return []
    sm = smooth_scores(frame_scores, fps)
    runs = mask_runs(sm >= thr); gap = int(round(C.MERGE_GAP_SEC * fps)); merged = []
    for r in runs:
        if merged and r[0] - merged[-1][1] - 1 <= gap:
            merged[-1][1] = r[1]
        else:
            merged.append(list(r))
    minlen = int(math.ceil(C.MIN_DUR_SEC * fps))
    return [r for r in merged if r[1] - r[0] + 1 >= minlen]


def form_intervals(frame_scores, timestamps, fps, thr, gate_ok=True):
    """Return [(t0, t1)] in seconds, exactly as the notebook."""
    return [(float(timestamps[a]), float(timestamps[b] + 1.0 / fps)) for a, b in form_interval_runs(frame_scores, fps, thr, gate_ok)]


def describe_intervals(frame_scores, timestamps, fps, thr, gate_ok=True):
    sm = smooth_scores(frame_scores, fps); out = []
    for i, (a, b) in enumerate(form_interval_runs(frame_scores, fps, thr, gate_ok), 1):
        seg = slice(a, b + 1); pk = a + int(np.argmax(sm[seg]))
        out.append(dict(id=i, start=float(timestamps[a]), end=float(timestamps[b] + 1.0 / fps),
                        duration=float(timestamps[b] + 1.0 / fps - timestamps[a]), first_idx=int(a), last_idx=int(b),
                        peak_idx=int(pk), peak_time=float(timestamps[pk]), peak_score=float(sm[pk]), mean_score=float(sm[seg].mean())))
    return out


def fmt_time(t):
    t = float(t); m, s = divmod(t, 60)
    return f"{int(m):02d}:{s:04.1f}"
