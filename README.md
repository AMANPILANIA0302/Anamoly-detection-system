# Violence / Anomaly Detection App (local, Streamlit)

Runs your **trained DINOv3 temporal model** (`artifacts/best_2fps_balanced_regularized_v1.pt`) on uploaded videos.
Nothing is retrained and no other architecture is used.

## Run

```bash
cd Violence-Detection-App
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
# install PyTorch for your machine first (https://pytorch.org), then:
pip install -r requirements.txt

# Hugging Face token (the DINOv3 repo is gated: accept its licence on the model page first)
cp .env.example .env        # edit .env, paste your token   (.env is git-ignored)
#   or: export HF_TOKEN=hf_...      or: huggingface-cli login

python scripts/verify_setup.py --backbone      # checks strict checkpoint load + backbone; add --video clip.mp4 for a full run
streamlit run app.py
```
The backbone (~350 MB) downloads once into the Hugging Face cache and is kept in memory by `st.cache_resource`.

## What the model actually is (from the notebook + checkpoint)
| Item | Value |
|---|---|
| Backbone | `facebook/dinov3-vitb16-pretrain-lvd1689m`, frozen, CLS token of `last_hidden_state`, 768-d, 4 register tokens |
| Preprocessing | RGB → /255 → bilinear (antialias) resize to 224×224 (no crop, aspect not kept) → ImageNet mean/std from the HF processor; fp16 autocast on CUDA; features stored as fp16 |
| Sampling | 2 FPS via `round(k/fps·native_fps)`; windows of 32 frames (16 s), stride 16 (8 s), last window shifted left; short videos padded with a validity mask |
| Temporal model | Linear 768→256 + LayerNorm + GELU + Dropout → BiLSTM(128) → temporal attention(128) → window head (1), parent head (5), specific head (13) |
| Pooling | **`lse`, r = 5** (see discrepancy below) |
| Video decision | sigmoid(video logit) ≥ **0.435** |
| Intervals | frame score = mean of covering window scores → 2 s moving average → ≥ **0.8453** → merge gaps ≤ 2 s → drop < 1 s → only if video is anomalous |
| Classes | 13 UCF-Crime classes; 5 parent classes (project-specific taxonomy). Class heads are trained on anomalous videos only |

### Discrepancies found and how they were resolved
1. **Pooling: `hp` says `lse`, `cfg` says `topk`.** The notebook's `load_model()` builds the model from `ck["hp"]` (`build_model(hp)` reads pooling from `hp`; `CFG["pooling"]` is only a default used when tuning is skipped). The app does the same → **`lse`**. Using `topk` would silently change the video score and the class-head inputs.
2. **Thresholds are not in the checkpoint.** They were computed in notebook cell 21 and exist only in that cell's saved output / `thresholds.json`. The app uses the printed values (video 0.435, frame 0.845269948…) exactly; they live in `config.py`.
3. **Grad-CAM mask:** the notebook feeds an all-True frame mask to the temporal model; the app passes the window's true mask so the explained score equals the app's score. Identical for videos ≥ 16 s.
4. `CFG["dropout"]=0.4` is irrelevant at inference (eval mode).

## Reliability — read this
Numbers below are copied from the notebook's printed test results (UCF-Crime test split, 290 videos), not measured by this app:
video ROC-AUC 0.951, accuracy 0.866, recall 0.929 · parent accuracy 0.543, specific accuracy 0.421 (Shooting 0% recall at parent level) ·
frame ROC-AUC 0.818, mean temporal IoU 0.167. **Anomaly detection is the strong output; class labels and interval boundaries are rough.**

## Layout
```
app.py                      Streamlit UI (Dashboard, Video Analysis, Temporal Analysis, Explainable AI, Reports)
config.py                   every constant, with provenance; HF token lookup (env / .env only)
model/architecture.py       exact model classes + loader mirroring notebook build_model(hp)
model/feature_extraction.py DINOv3 loading + notebook-identical frame embedding
model/inference.py          strict checkpoint load, predict_video port, interval post-processing
model/results.py            result container
utils/temporal.py           windows, frame scores, smoothing, intervals (numpy only)
utils/video_processing.py   probing/validation, notebook frame sampler
utils/visualization.py      Plotly charts      utils/overlay.py heatmap blend
utils/report_generator.py   PDF (reportlab + matplotlib)
explainability/gradcam.py   port of the notebook's DinoGradCAM
scripts/verify_setup.py     run after install      tests/  tests that need no torch/GPU
```
Uploaded videos are cached in `app_data/uploads/` (delete freely); history is `app_data/history.json`.
Limits: 30 min per video (`VD_MAX_MINUTES`), formats MP4/AVI/MOV.

## 🚀 Live Demo

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)]([YOUR_STREAMLIT_URL](https://anamoly-detection-system-m3dlykp99nybpf3sk5fjq5.streamlit.app/))

**Live Application:** [Click Here]([YOUR_STREAMLIT_URL](https://anamoly-detection-system-m3dlykp99nybpf3sk5fjq5.streamlit.app/))
