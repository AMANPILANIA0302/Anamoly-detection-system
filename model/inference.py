"""Checkpoint loading and video-level inference (notebook cell 20 predict_video + cells 21/24 post-processing)."""
from __future__ import annotations
import time
import numpy as np
import torch
import config as C
from model.architecture import build_model_from_checkpoint
from utils import temporal as T
from model.results import AnalysisResult


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_temporal_model(path=C.ARTIFACT_PATH, device=None):
    """Load checkpoint, rebuild the model from its stored hp/cfg and load weights with strict=True."""
    device = device or get_device()
    ck = torch.load(str(path), map_location=device, weights_only=False)   # own trusted file: contains numpy scalars
    # consistency checks between checkpoint and config.py (nothing silently reconciled)
    assert ck["model_id"] == C.MODEL_ID, f"checkpoint model_id {ck['model_id']} != {C.MODEL_ID}"
    assert ck["exp_cfg"] == dict(fps=C.SAMPLING_FPS, window_size=C.WINDOW_SIZE, stride=C.STRIDE), ck["exp_cfg"]
    assert list(ck["spec_classes"]) == C.SPECIFIC_CLASSES and list(ck["parent_classes"]) == C.PARENT_CLASSES
    model = build_model_from_checkpoint(ck).to(device)
    keys = model.load_state_dict(ck["model_state"], strict=True)          # raises on missing/unexpected/shape mismatch
    model.eval()
    info = dict(pooling=ck["hp"]["pooling"], lam=ck["hp"]["lam"], best_epoch=ck["epoch"], val=ck["val"],
                missing_keys=list(keys.missing_keys), unexpected_keys=list(keys.unexpected_keys),
                n_params=sum(p.numel() for p in model.parameters()), exp_cfg=ck["exp_cfg"],
                cfg_pooling_unused=ck["cfg"]["pooling"])
    return model, info


@torch.no_grad()
def predict_from_features(model, feats_fp16: np.ndarray, device):
    """Same as notebook predict_video: fp16 features gathered per window, fp32 model, no autocast."""
    n = len(feats_fp16)
    starts, idx, valid = T.make_window_index(n, C.WINDOW_SIZE, C.STRIDE)
    x = torch.from_numpy(feats_fp16[idx]).to(device)[None]
    fv = torch.from_numpy(valid).to(device)[None]
    wm = torch.ones(1, len(starts), dtype=torch.bool, device=device)
    t0 = time.time(); out = model(x, fv, wm)
    if device.type == "cuda":
        torch.cuda.synchronize()
    ms = (time.time() - t0) * 1000
    wp = torch.sigmoid(out["win_logit"][0].float()).cpu().numpy()
    return dict(video_prob=torch.sigmoid(out["video_logit"][0].float()).item(),
                parent_probs=torch.softmax(out["parent_logits"][0].float(), -1).cpu().numpy(),
                spec_probs=torch.softmax(out["spec_logits"][0].float(), -1).cpu().numpy(),
                win_prob=wp, win_logit=out["win_logit"][0].float().cpu().numpy(), starts=starts,
                pool_weights=out["pool_weights"][0].cpu().numpy(), infer_ms=ms,
                frame_scores=T.window_scores_to_frame_scores(wp, starts, C.WINDOW_SIZE, n))


def analyze_video(path, sha1, probe, extractor, model, pooling, device, progress_cb=None) -> AnalysisResult:
    expected = int(np.floor((probe["frame_count"] - 1) / probe["fps"] * C.SAMPLING_FPS)) + 1
    ex = extractor.extract_video(path, probe["fps"], expected, progress_cb)
    p = predict_from_features(model, ex["features"], device)
    is_anom = p["video_prob"] >= C.VIDEO_THRESHOLD
    gate = (p["video_prob"] >= C.VIDEO_THRESHOLD) if C.GATE_INTERVALS_BY_VIDEO else True
    ivs = T.describe_intervals(p["frame_scores"], ex["timestamps"], C.SAMPLING_FPS, C.FRAME_THRESHOLD, gate)
    return AnalysisResult(video=probe, sha1=sha1, video_prob=p["video_prob"], is_anomaly=bool(is_anom),
                          parent_probs=p["parent_probs"], spec_probs=p["spec_probs"], win_prob=p["win_prob"],
                          win_starts=p["starts"], pool_weights=p["pool_weights"], frame_scores=p["frame_scores"],
                          smoothed=T.smooth_scores(p["frame_scores"], C.SAMPLING_FPS), timestamps=ex["timestamps"],
                          frame_idx=ex["frame_idx"], intervals=ivs, features=ex["features"],
                          extract_seconds=ex["seconds"], infer_ms=p["infer_ms"], device=str(device), pooling=pooling)
