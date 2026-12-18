"""Central configuration. Every value below is copied from the training notebook (x.ipynb) or its saved
outputs; the provenance of each group is stated next to it. Nothing here was tuned for the app."""
from __future__ import annotations
import os
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
ARTIFACT_PATH = Path(os.environ.get("VD_CHECKPOINT", APP_DIR / "artifacts" / "best_2fps_balanced_regularized_v1.pt"))
DATA_DIR = APP_DIR / "app_data"
UPLOAD_DIR = DATA_DIR / "uploads"
HISTORY_PATH = DATA_DIR / "history.json"
for _d in (DATA_DIR, UPLOAD_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ---- backbone (notebook cell 2 / cell 9) -----------------------------------------------------------------
MODEL_ID = "facebook/dinov3-vitb16-pretrain-lvd1689m"
FEAT_DIM, PATCH_SIZE, NUM_REGISTER_TOKENS, INPUT_SIZE = 768, 16, 4, 224
EXTRACT_BATCH = 64

# ---- sampling / windows: EXPERIMENTS["2fps"] in the notebook; also stored in the checkpoint as exp_cfg ----
SAMPLING_FPS, WINDOW_SIZE, STRIDE = 2, 32, 16

# ---- temporal model hyper-parameters (CFG in notebook cell 2) ---------------------------------------------
PROJ_DIM, LSTM_HIDDEN, ATTN_HIDDEN, DROPOUT = 256, 128, 128, 0.4
TOPK_RATIO, LSE_R = 0.2, 5.0
# Pooling mode is NOT taken from this file: the checkpoint's `hp["pooling"]` ('lse') is authoritative,
# exactly as in the notebook's load_model(). CFG["pooling"]='topk' in the checkpoint is an unused default.

# ---- classes (notebook cell 2) ----------------------------------------------------------------------------
SPECIFIC_CLASSES = ["Abuse", "Arrest", "Arson", "Assault", "RoadAccidents", "Burglary", "Explosion",
                    "Fighting", "Robbery", "Shooting", "Shoplifting", "Stealing", "Vandalism"]
PARENT_MAP = {
    "Violence": ["Fighting", "Assault", "Abuse"],
    "Theft and Property Crime": ["Shoplifting", "Stealing", "Burglary", "Robbery"],
    "Weapon-related Incidents": ["Shooting"],
    "Fire and Explosive Events": ["Arson", "Explosion"],
    "Public Safety Incidents": ["RoadAccidents", "Arrest", "Vandalism"],
}
PARENT_CLASSES = list(PARENT_MAP.keys())
SPEC2PARENT = {s: p for p, ss in PARENT_MAP.items() for s in ss}
pretty = lambda c: {"RoadAccidents": "Road Accidents"}.get(c, c)

# ---- post-processing (CFG in notebook cell 2) -------------------------------------------------------------
SMOOTH_SEC, MERGE_GAP_SEC, MIN_DUR_SEC, GATE_INTERVALS_BY_VIDEO = 2.0, 2.0, 1.0, True

# ---- thresholds --------------------------------------------------------------------------------------------
# NOT stored in the checkpoint. They were selected on the validation split in notebook cell 21 and printed
# there (saved cell output / thresholds.json). Copied verbatim for the "2fps" model.
VIDEO_THRESHOLD = 0.435                    # max-F1 on validation videos
FRAME_THRESHOLD = 0.845269948244095        # 0.95 quantile of smoothed frame scores of validation Normal videos

# ---- reference metrics printed by the notebook (official UCF-Crime test split, 290 videos, "2fps" model) ----
NOTEBOOK_TEST_METRICS = {
    "Video accuracy": 0.8655, "Video precision": 0.8176, "Video recall": 0.9286, "Video F1": 0.8696,
    "Video ROC-AUC": 0.9512, "Video average precision": 0.9525,
    "Parent-class accuracy (anomalous videos)": 0.5429, "Specific-class accuracy (anomalous videos)": 0.4214,
    "Frame-level ROC-AUC": 0.8180, "Mean temporal IoU": 0.1673, "Event recall @ IoU 0.1": 0.4103,
    "Event recall @ IoU 0.5": 0.0769,
}
LIMITATIONS = [
    "Binary anomaly detection is the strongest output (notebook test ROC-AUC 0.951).",
    "Parent/specific classification is weak (test accuracy 54% / 42%); 'Shooting' had 0% recall at parent level in the notebook test set. Treat these labels as hints.",
    "Temporal localisation is coarse (mean IoU 0.17, event recall@0.5 only 7.7%). Intervals show where the model's score is high, not exact event boundaries.",
    "The model was trained on UCF-Crime surveillance footage; other video domains may behave differently.",
    "The parent taxonomy is a project-specific grouping, not an official UCF-Crime hierarchy.",
]

# ---- app limits (application behaviour only; do not affect the model's maths) -------------------------------
ALLOWED_EXTS = {".mp4", ".avi", ".mov"}
MAX_VIDEO_MINUTES = float(os.environ.get("VD_MAX_MINUTES", 30))
MAX_UPLOAD_MB = 1024


def get_hf_token() -> str | None:
    """HF token from env (HF_TOKEN / HUGGINGFACE_HUB_TOKEN) or a local, git-ignored `.env` file. Never logged."""
    for k in ("HF_TOKEN", "HUGGINGFACE_HUB_TOKEN"):
        if os.environ.get(k):
            return os.environ[k].strip()
    env = APP_DIR / ".env"
    if env.exists():
        for line in env.read_text(errors="ignore").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                if k.strip() in ("HF_TOKEN", "HUGGINGFACE_HUB_TOKEN") and v.strip():
                    return v.strip().strip("'\"")
    # Streamlit Cloud secrets
    try:
        import streamlit as st
        if st.secrets.get("HF_TOKEN"):
            return st.secrets["HF_TOKEN"]
    except Exception:
        pass
    return None   # falls back to a token cached by `huggingface-cli login`, if any
