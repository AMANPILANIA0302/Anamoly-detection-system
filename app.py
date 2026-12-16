"""Violence / Anomaly Detection - local Streamlit app around the trained DINOv3 temporal model."""
from __future__ import annotations
import time
import numpy as np
import pandas as pd
import streamlit as st
import config as C
from utils import temporal as T
from utils.video_processing import VideoError, probe_video, read_native_frames, sha1_of_bytes
from utils.history import load_history, add_history, clear_history
from utils import visualization as V
from utils.report_generator import build_report

st.set_page_config(page_title="Violence Detection | DINOv3", page_icon="🛡️", layout="wide")
st.markdown("""<style>.block-container{padding-top:1.5rem} div[data-testid="stMetric"]{background:rgba(120,130,160,.10);padding:12px 16px;border-radius:12px}</style>""", unsafe_allow_html=True)

# ------------------------------------------------------------------ cached resources
@st.cache_resource(show_spinner="Loading trained temporal model...")
def get_temporal():
    from model.inference import load_temporal_model, get_device
    dev = get_device(); model, info = load_temporal_model(C.ARTIFACT_PATH, dev)
    return model, info, dev


@st.cache_resource(show_spinner="Loading DINOv3 backbone (first run downloads ~350 MB from Hugging Face)...")
def get_extractor():
    from model.feature_extraction import load_backbone, DinoV3FeatureExtractor
    _, _, dev = get_temporal()
    bb, proc = load_backbone(dev, C.MODEL_ID, C.get_hf_token())
    return DinoV3FeatureExtractor(bb, proc, dev), bb


@st.cache_resource(show_spinner=False)
def get_cam_engine():
    from explainability.gradcam import DinoGradCAM
    model, _, _ = get_temporal(); ex, bb = get_extractor()
    return DinoGradCAM(bb, model, ex)


def need_result(anomalous=False):
    r = st.session_state.get("result")
    if r is None:
        st.info("No analysis yet. Go to **Video Analysis** and run detection on a video."); st.stop()
    if anomalous and not r.is_anomaly:
        st.success(f"'{r.video['filename']}' was classified **Normal** (score {r.video_prob:.3f} < {r.video_threshold}). "
                   "As in the training notebook, intervals and Grad-CAM are produced only for videos flagged anomalous."); st.stop()
    return r


def show_video(path, start=None, end=None):
    kw = {}
    if start is not None:
        kw["start_time"] = int(start)
        if end is not None:
            kw["end_time"] = int(np.ceil(end))
    try:
        st.video(str(path), **kw)
    except TypeError:
        st.video(str(path), start_time=int(start or 0))


def frame_thumbs(r, picks):
    nat = [int(r.frame_idx[i]) for _, i in picks]; fr = read_native_frames(r.video["path"], nat)
    cols = st.columns(len(picks))
    for c, (lab, i) in zip(cols, picks):
        im = fr.get(int(r.frame_idx[i]))
        if im is not None:
            c.image(im, caption=f"{lab} - {T.fmt_time(r.timestamps[i])}")


# ------------------------------------------------------------------ sidebar
st.sidebar.title("🛡️ Violence Detection")
page = st.sidebar.radio("Navigate", ["Dashboard", "Video Analysis", "Temporal Analysis", "Explainable AI", "Reports"], label_visibility="collapsed")
try:
    _m, MINFO, DEV = get_temporal()
    st.sidebar.success(f"Model loaded ({DEV.type.upper()})")
    if DEV.type == "cpu":
        st.sidebar.warning("No CUDA GPU: DINOv3 feature extraction on CPU is slow (works, but expect minutes for long videos).")
except Exception as e:
    st.sidebar.error("Model failed to load"); st.error(f"Could not load the trained checkpoint at `{C.ARTIFACT_PATH}`:\n\n`{type(e).__name__}: {e}`"); st.stop()
if st.session_state.get("result") is not None:
    st.sidebar.caption(f"Current video: **{st.session_state['result'].video['filename']}**")

# ------------------------------------------------------------------ pages
if page == "Dashboard":
    st.title("Violence & Anomaly Detection")
    st.caption("Local analysis with a frozen DINOv3 ViT-B/16 backbone and a trained BiLSTM + temporal-attention + MIL model (UCF-Crime).")
    hist = load_history(); n = len(hist); na = sum(h["prediction"] == "Anomalous" for h in hist)
    c = st.columns(4); c[0].metric("Videos analysed", n); c[1].metric("Anomalous", na); c[2].metric("Normal", n - na)
    c[3].metric("Anomaly rate", f"{(na / n * 100 if n else 0):.0f}%")
    if n:
        f1, f2 = V.history_charts(hist); a, b = st.columns(2); a.plotly_chart(f1); 
        if f2 is not None: b.plotly_chart(f2)
        st.subheader("Recent analyses")
        df = pd.DataFrame(hist[::-1][:15])[["analysed_at", "filename", "duration_s", "prediction", "score", "parent", "specific", "n_intervals"]]
        st.dataframe(df, hide_index=True)
        if st.button("Clear history"): clear_history(); st.rerun()
    else:
        st.info("No videos analysed yet.")
    st.subheader("Model information")
    a, b = st.columns(2)
    with a:
        st.markdown(f"""
- **Backbone:** `{C.MODEL_ID}` (frozen; CLS token, 768-d)
- **Temporal model:** Linear 768→256 + LayerNorm + GELU → BiLSTM(128) → temporal attention → window head, parent head (5), specific head (13)
- **Pooling (from checkpoint hp):** `{MINFO['pooling']}` MIL pooling (r = {C.LSE_R})
- **Sampling:** {C.SAMPLING_FPS} FPS · window {C.WINDOW_SIZE} frames (16 s) · stride {C.STRIDE} · input {C.INPUT_SIZE}²
- **Thresholds:** video {C.VIDEO_THRESHOLD} · frame {C.FRAME_THRESHOLD:.4f} (validation-derived, from the notebook)
- **Checkpoint:** best epoch {MINFO['best_epoch']} · {MINFO['n_params']:,} trainable-model parameters · strict load: missing={len(MINFO['missing_keys'])}, unexpected={len(MINFO['unexpected_keys'])}""")
    with b:
        st.markdown("**Reference test-set results printed by the training notebook** (UCF-Crime official test, 290 videos)")
        st.dataframe(pd.DataFrame({"Metric": list(C.NOTEBOOK_TEST_METRICS), "Value": [f"{v:.4f}" for v in C.NOTEBOOK_TEST_METRICS.values()]}), hide_index=True)
    with st.expander("Known limitations", expanded=True):
        for l in C.LIMITATIONS: st.markdown(f"- {l}")

elif page == "Video Analysis":
    st.title("Video Analysis")
    up = st.file_uploader("Upload a video (MP4, AVI or MOV)", type=["mp4", "avi", "mov"])
    if up is not None:
        data = up.getvalue(); sha = sha1_of_bytes(data)
        path = C.UPLOAD_DIR / f"{sha}{'.' + up.name.rsplit('.', 1)[-1].lower() if '.' in up.name else ''}"
        if not path.exists(): path.write_bytes(data)
        try:
            probe = probe_video(path); probe["filename"] = up.name
        except VideoError as e:
            st.error(f"Invalid video: {e}"); st.stop()
        a, b = st.columns([3, 2])
        with a: show_video(path)
        with b:
            st.metric("Duration", T.fmt_time(probe["duration"])); st.write(f"**Resolution:** {probe['width']}×{probe['height']}  \n**Native FPS:** {probe['fps']:.2f}  \n**Frames:** {probe['frame_count']:,}  \n**Size:** {probe['size_bytes']/1e6:.1f} MB")
            st.caption(f"Will be sampled at {C.SAMPLING_FPS} FPS → ≈{int(probe['duration']*C.SAMPLING_FPS)+1} frames.")
        if st.button("▶ Run detection", type="primary"):
            try:
                from model.inference import analyze_video
                ex, _ = get_extractor(); model, info, dev = get_temporal()
                bar = st.progress(0.0, text="Extracting DINOv3 features...")
                res = analyze_video(path, sha, probe, ex, model, info["pooling"], dev, progress_cb=lambda f: bar.progress(f, text=f"Extracting DINOv3 features... {f*100:.0f}%"))
                bar.empty(); st.session_state["result"] = res
                top_s, top_p = res.top_k("spec", 1)[0], res.top_k("parent", 1)[0]
                add_history(dict(sha1=sha, filename=up.name, duration_s=round(probe["duration"], 1), prediction="Anomalous" if res.is_anomaly else "Normal",
                                 score=round(res.video_prob, 4), parent=res.parent_label, specific=res.spec_label, n_intervals=len(res.intervals)))
            except VideoError as e:
                st.error(f"Video error: {e}")
            except Exception as e:
                st.error(f"Analysis failed: {type(e).__name__}: {e}")
    r = st.session_state.get("result")
    if r is not None:
        st.divider(); st.subheader(f"Result - {r.video['filename']}")
        a, b = st.columns([1, 1])
        with a: st.plotly_chart(V.gauge(r.video_prob, r.video_threshold))
        with b:
            if r.is_anomaly: st.error(f"### ⚠️ ANOMALOUS\nscore **{r.video_prob:.3f}** ≥ threshold {r.video_threshold}")
            else: st.success(f"### ✅ NORMAL\nscore **{r.video_prob:.3f}** < threshold {r.video_threshold}")
            st.caption("The score is the sigmoid of the MIL-pooled window logit. It is a model score, not a calibrated probability of a crime.")
            m = st.columns(3); m[0].metric("Suspicious intervals", len(r.intervals)); m[1].metric("Feature extraction", f"{r.extract_seconds:.1f}s"); m[2].metric("Model forward", f"{r.infer_ms:.0f} ms")
        if r.is_anomaly:
            c1, c2 = st.columns(2)
            c1.plotly_chart(V.prob_bars(r.top_k("parent", 5), "Parent class", V.BLUE)); c2.plotly_chart(V.prob_bars(r.top_k("spec", 5), "Specific class (top 5)", "#f76b15"))
            st.markdown(f"**Predicted:** {r.spec_label} → parent *{r.parent_label}* · hierarchy consistent: **{'yes' if r.hierarchy_consistent else 'no'}**")
            st.warning("Class labels are far less reliable than the anomaly score (notebook test accuracy: parent 54%, specific 42%; Shooting was never recognised at parent level). Use them as hints.")
        else:
            st.info("Class heads were trained only on anomalous videos, so no parent/specific class is reported for a Normal prediction.")

elif page == "Temporal Analysis":
    st.title("Temporal Analysis"); r = need_result()
    st.caption(f"{r.video['filename']} · {len(r.timestamps)} sampled frames · {len(r.win_starts)} windows (32 frames = 16 s, stride 8 s)")
    sel = None
    if r.intervals:
        labels = {i["id"]: f"#{i['id']}  {T.fmt_time(i['start'])} → {T.fmt_time(i['end'])}  ({i['duration']:.0f}s)" for i in r.intervals}
        sel = st.selectbox("Inspect interval", list(labels), format_func=labels.get)
    st.plotly_chart(V.timeline(r, sel))
    if not r.is_anomaly:
        st.success("Video classified Normal: intervals are not reported (gated by the video score, as in the notebook). The curves are still shown for transparency.")
    elif not r.intervals:
        st.info(f"No smoothed frame score reached the frame threshold ({C.FRAME_THRESHOLD:.3f}), so no interval is reported even though the video-level score is above threshold.")
    if r.intervals:
        st.dataframe(pd.DataFrame([dict(Interval=i["id"], Start=T.fmt_time(i["start"]), End=T.fmt_time(i["end"]), **{"Duration (s)": round(i["duration"], 1)}, Peak=T.fmt_time(i["peak_time"]),
                                         **{"Peak score": round(i["peak_score"], 3), "Mean score": round(i["mean_score"], 3)}) for i in r.intervals]), hide_index=True)
        iv = next(i for i in r.intervals if i["id"] == sel)
        a, b = st.columns([3, 2])
        with a: show_video(r.video["path"], iv["start"], iv["end"])
        with b:
            st.markdown(f"**Interval #{iv['id']}** — {T.fmt_time(iv['start'])} to {T.fmt_time(iv['end'])}  \nPeak {iv['peak_score']:.3f} at {T.fmt_time(iv['peak_time'])}; mean {iv['mean_score']:.3f}")
            st.caption("Intervals mark where the model's smoothed score is high; localisation is coarse (notebook mean IoU 0.17).")
        frame_thumbs(r, [("start", iv["first_idx"]), ("peak", iv["peak_idx"]), ("end", iv["last_idx"])])

elif page == "Explainable AI":
    st.title("Explainable AI - Grad-CAM"); r = need_result(anomalous=True)
    st.markdown("Grad-CAM is computed with the **notebook's method**: the chosen frame is re-embedded by the frozen DINOv3 with gradients, placed in its cached 32-frame window, and the temporal model's score is back-propagated to the 14×14 patch tokens of DINOv3's second-to-last layer. Nothing is generated unless you press the button.")
    if not r.intervals:
        st.info("No interval above the frame threshold, so there is no frame to explain (the notebook only explains frames above that threshold)."); st.stop()
    a, b = st.columns(2)
    iv_id = a.selectbox("Interval", [i["id"] for i in r.intervals], format_func=lambda i: f"#{i}  {T.fmt_time(r.intervals[i-1]['start'])} → {T.fmt_time(r.intervals[i-1]['end'])}")
    iv = r.intervals[iv_id - 1]; ks = list(range(iv["first_idx"], iv["last_idx"] + 1))
    k = b.select_slider("Frame (time)", ks, value=iv["peak_idx"], format_func=lambda k: T.fmt_time(r.timestamps[k]))
    c = st.columns(3)
    target = c[0].radio("Explain score", ["anomaly", "specific"], format_func=lambda x: "Anomaly logit" if x == "anomaly" else "Predicted specific-class logit", horizontal=False)
    method = c[1].radio("Method", ["gradcam", "gradxact"], format_func=lambda x: "Grad-CAM (notebook default)" if x == "gradcam" else "Gradient × activation", horizontal=False)
    deletion = c[2].checkbox("Also run deletion sanity check", help="Greys out the top 25% CAM patches vs random 25% and compares anomaly-logit drops.")
    if st.button("Generate explanation", type="primary"):
        try:
            from explainability.gradcam import explain_frame_of_result
            with st.spinner("Computing gradients through DINOv3..."):
                rec = explain_frame_of_result(get_cam_engine(), r, int(k), target, method, deletion)
            r.gradcam = [g for g in r.gradcam if (g["frame_k"], g["target"], g["method"]) != (rec["frame_k"], target, method)] + [rec]
        except Exception as e:
            st.error(f"Grad-CAM failed: {type(e).__name__}: {e}")
    for g in reversed(r.gradcam):
        heat, ov = V.heatmap_overlay(g["frame"], g["cam"])
        st.markdown(f"**t = {T.fmt_time(g['timestamp'])}** · native frame {g['native_frame']} · frame score {g['frame_score']:.3f} · window {g['window']} (score {g['window_score']:.3f}) · target: {g['target']} · {g['method']}")
        cc = st.columns(3); cc[0].image(g["frame"], caption="original frame"); cc[1].image(heat, caption="Grad-CAM heatmap"); cc[2].image(ov, caption="overlay")
        ck = g["checks"]
        with st.expander("Diagnostics"):
            st.write(f"Patch tokens: {ck['patch_tokens']} (grid {ck['patch_grid']}), register tokens: {ck['register_tokens']} · gradient finite & non-zero: {ck['grad_available']} · cosine(recomputed, cached embedding) = {ck['emb_cos_to_cached']:.4f} · explained score = {g['score']:.3f}")
            if "deletion" in g:
                d = g["deletion"]; st.write(f"Deletion check - anomaly-logit drop: top-CAM patches **{d['drop_top']:+.3f}** vs random patches **{d['drop_random']:+.3f}** (single frame; a sanity check, not proof of faithfulness).")
    if not r.gradcam: st.info("No explanation generated yet.")

elif page == "Reports":
    st.title("Reports"); r = need_result()
    st.write(f"Report for **{r.video['filename']}** — {'ANOMALOUS' if r.is_anomaly else 'NORMAL'} (score {r.video_prob:.3f}); {len(r.intervals)} interval(s); {len(r.gradcam)} Grad-CAM frame(s) will be included.")
    if r.is_anomaly and not r.gradcam:
        st.caption("Tip: generate Grad-CAM in the Explainable AI page first if you want heatmaps in the PDF.")
    if st.button("Build PDF report", type="primary"):
        try:
            with st.spinner("Building PDF..."): st.session_state["pdf"] = (r.sha1, len(r.gradcam), build_report(r))
        except Exception as e:
            st.error(f"Report generation failed: {type(e).__name__}: {e}")
    p = st.session_state.get("pdf")
    if p and p[0] == r.sha1:
        st.download_button("⬇ Download PDF", p[2], file_name=f"report_{r.video['filename'].rsplit('.',1)[0]}.pdf", mime="application/pdf")
        if p[1] != len(r.gradcam): st.caption("Grad-CAM selection changed since this PDF was built; rebuild to include the latest.")
