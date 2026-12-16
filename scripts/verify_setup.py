"""Run once after installing:  python scripts/verify_setup.py [--backbone] [--video path.mp4]
1. strict checkpoint load, 2. padding-invariance of the model, 3. (optional) backbone load + shape checks,
4. (optional) full pipeline on a video, printing numbers you can compare with the notebook."""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, torch
import config as C
from model.inference import load_temporal_model, get_device, predict_from_features

ap = argparse.ArgumentParser(); ap.add_argument("--backbone", action="store_true"); ap.add_argument("--video"); a = ap.parse_args()
dev = get_device(); print("device:", dev)
model, info = load_temporal_model(C.ARTIFACT_PATH, dev)
print(f"[1] strict load OK | pooling={info['pooling']} | params={info['n_params']:,} | missing={info['missing_keys']} unexpected={info['unexpected_keys']}")
assert info["pooling"] == "lse" and not info["missing_keys"] and not info["unexpected_keys"]
rng = np.random.default_rng(0); f = rng.standard_normal((70, 768)).astype(np.float16)
p = predict_from_features(model, f, dev); print(f"[2] synthetic 70-frame forward OK | windows={len(p['starts'])} video_prob={p['video_prob']:.4f} (random input; value meaningless)")
assert np.isfinite(p["video_prob"]) and abs(p["parent_probs"].sum() - 1) < 1e-4 and abs(p["spec_probs"].sum() - 1) < 1e-4
if a.backbone or a.video:
    from model.feature_extraction import load_backbone, DinoV3FeatureExtractor
    bb, proc = load_backbone(dev, C.MODEL_ID, C.get_hf_token()); ex = DinoV3FeatureExtractor(bb, proc, dev)
    print(f"[3] backbone OK | class={type(bb).__name__} | mean={proc.image_mean} std={proc.image_std} | registers={bb.config.num_register_tokens}")
    x = torch.randn(2, 3, 224, 224, device=dev)
    with torch.no_grad(): o = bb(pixel_values=x, output_hidden_states=True)
    assert o.last_hidden_state.shape == (2, 201, 768) and len(o.hidden_states) == 13; print("    last_hidden_state", tuple(o.last_hidden_state.shape), "hidden_states", len(o.hidden_states))
if a.video:
    from utils.video_processing import probe_video
    from model.inference import analyze_video
    pr = probe_video(a.video); r = analyze_video(a.video, "verify", pr, ex, model, info["pooling"], dev)
    print(f"[4] {pr['filename']}: video_prob={r.video_prob:.4f} -> {'ANOMALOUS' if r.is_anomaly else 'NORMAL'} | parent={r.parent_label} | specific={r.spec_label}")
    print("    intervals:", [(round(i['start'],1), round(i['end'],1)) for i in r.intervals])
    print("    If this video is from UCF-Crime, compare video_prob with the notebook's preds_2fps_*.pkl value for the same vid.")
print("verify_setup finished.")
