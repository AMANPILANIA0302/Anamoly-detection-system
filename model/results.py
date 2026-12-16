"""Torch-free result container."""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
import config as C


@dataclass
class AnalysisResult:
    video: dict
    sha1: str
    video_prob: float
    is_anomaly: bool
    parent_probs: np.ndarray
    spec_probs: np.ndarray
    win_prob: np.ndarray
    win_starts: np.ndarray
    pool_weights: np.ndarray
    frame_scores: np.ndarray
    smoothed: np.ndarray
    timestamps: np.ndarray
    frame_idx: np.ndarray
    intervals: list
    features: np.ndarray
    extract_seconds: float
    infer_ms: float
    device: str
    pooling: str
    video_threshold: float = C.VIDEO_THRESHOLD
    frame_threshold: float = C.FRAME_THRESHOLD
    gradcam: list = field(default_factory=list)

    @property
    def parent_label(self):
        return "Normal" if not self.is_anomaly else C.PARENT_CLASSES[int(np.argmax(self.parent_probs))]

    @property
    def spec_label(self):
        return "Normal" if not self.is_anomaly else C.pretty(C.SPECIFIC_CLASSES[int(np.argmax(self.spec_probs))])

    @property
    def hierarchy_consistent(self):
        if not self.is_anomaly:
            return None
        return C.SPEC2PARENT[C.SPECIFIC_CLASSES[int(np.argmax(self.spec_probs))]] == self.parent_label

    def top_k(self, which="spec", k=3):
        probs, names = (self.spec_probs, [C.pretty(c) for c in C.SPECIFIC_CLASSES]) if which == "spec" else (self.parent_probs, C.PARENT_CLASSES)
        return [(names[i], float(probs[i])) for i in np.argsort(-probs)[:k]]
