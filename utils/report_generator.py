"""PDF report (reportlab). Charts are drawn with matplotlib so no browser/kaleido is needed."""
from __future__ import annotations
import io, time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image as RLImage, PageBreak, KeepTogether
import config as C
from utils.temporal import fmt_time
from utils.overlay import heatmap_overlay


def _png(fig, dpi=150):
    buf = io.BytesIO(); fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight"); plt.close(fig); buf.seek(0); return buf


def timeline_png(result):
    t = result.timestamps; fps = C.SAMPLING_FPS
    fig, ax = plt.subplots(2, 1, figsize=(9, 5), sharex=True, gridspec_kw=dict(height_ratios=[1, 2]))
    for i, (s, p) in enumerate(zip(result.win_starts, result.win_prob)):
        e = min(s + C.WINDOW_SIZE, len(t)) - 1; ax[0].hlines(p, t[s], t[e] + 1 / fps, color=f"C{i % 2}", lw=3)
    ax[0].set_ylim(0, 1.02); ax[0].set_ylabel("window score")
    ax[1].plot(t, result.frame_scores, lw=1, color="grey", label="frame score"); ax[1].plot(t, result.smoothed, lw=2, color="#3e63dd", label="smoothed (2 s)")
    ax[1].axhline(C.FRAME_THRESHOLD, color="k", ls="--", lw=1, label=f"frame threshold {C.FRAME_THRESHOLD:.3f}")
    ax[1].set_ylim(0, 1.02); ax[1].set_ylabel("frame score"); ax[1].set_xlabel("time (s)"); ax[1].legend(fontsize=7, loc="upper right")
    for a in ax:
        for iv in result.intervals:
            a.axvspan(iv["start"], iv["end"], color="red", alpha=0.18)
    fig.tight_layout(); return _png(fig)


def _img(buf, width_cm):
    w, h = Image.open(buf).size; buf.seek(0)
    return RLImage(buf, width=width_cm * cm, height=width_cm * cm * h / w)


def _arr_png(arr):
    b = io.BytesIO(); Image.fromarray(arr).save(b, format="PNG"); b.seek(0); return b


def build_report(result, model_info: dict | None = None) -> bytes:
    ss = getSampleStyleSheet()
    H1 = ParagraphStyle("H1", parent=ss["Title"], fontSize=20, spaceAfter=6)
    H2 = ParagraphStyle("H2", parent=ss["Heading2"], textColor=colors.HexColor("#3e63dd"), spaceBefore=10)
    small = ParagraphStyle("small", parent=ss["BodyText"], fontSize=8, textColor=colors.grey)
    body = ss["BodyText"]
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm, bottomMargin=1.8 * cm, title="Violence Detection Report")
    v = result.video; S = []

    def table(rows, widths, header=True):
        t = Table(rows, colWidths=widths)
        st = [("FONTSIZE", (0, 0), (-1, -1), 9), ("GRID", (0, 0), (-1, -1), 0.4, colors.lightgrey), ("VALIGN", (0, 0), (-1, -1), "TOP"),
              ("ROWBACKGROUNDS", (0, 1 if header else 0), (-1, -1), [colors.white, colors.HexColor("#f6f7fb")])]
        if header:
            st += [("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#3e63dd")), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white)]
        t.setStyle(TableStyle(st)); return t

    S += [Paragraph("Violence / Anomaly Detection Report", H1), Paragraph(f"Generated {time.strftime('%Y-%m-%d %H:%M:%S')} &nbsp;|&nbsp; DINOv3 ViT-B/16 + BiLSTM + temporal attention + MIL (2 FPS model)", small)]
    S += [Paragraph("1. Video information", H2), table([
        ["File", v["filename"]], ["SHA-1", result.sha1], ["Duration", f"{v['duration']:.1f} s ({fmt_time(v['duration'])})"],
        ["Resolution / native FPS", f"{v['width']}x{v['height']} @ {v['fps']:.2f}"], ["Native frames", str(v["frame_count"])],
        ["Sampled frames (2 FPS)", str(len(result.timestamps))], ["Windows (32 frames, stride 16)", str(len(result.win_starts))],
        ["File size", f"{v['size_bytes']/1e6:.1f} MB"]], [5 * cm, 12 * cm], header=False)]
    verdict = "ANOMALOUS" if result.is_anomaly else "NORMAL"
    S += [Paragraph("2. Prediction", H2), table([
        ["Verdict", verdict], ["Video anomaly score", f"{result.video_prob:.4f}  (decision threshold {result.video_threshold:.3f})"],
        ["Parent class", f"{result.parent_label}" + (f"  ({result.top_k('parent',1)[0][1]*100:.1f}%)" if result.is_anomaly else "")],
        ["Specific class", f"{result.spec_label}" + (f"  ({result.top_k('spec',1)[0][1]*100:.1f}%)" if result.is_anomaly else "")],
        ["Pooling / device", f"{result.pooling} / {result.device}"]], [5 * cm, 12 * cm], header=False)]
    if result.is_anomaly:
        rows = [["Parent class", "Prob."]] + [[n, f"{p*100:.1f}%"] for n, p in result.top_k("parent", 5)]
        rows2 = [["Specific class (top 5)", "Prob."]] + [[n, f"{p*100:.1f}%"] for n, p in result.top_k("spec", 5)]
        S += [Spacer(1, 6), table(rows, [11 * cm, 3 * cm]), Spacer(1, 6), table(rows2, [11 * cm, 3 * cm])]
        S += [Paragraph("Class probabilities come from heads that were trained only on anomalous videos; they are meaningful only for videos flagged anomalous.", small)]
    else:
        S += [Paragraph("Video is below the anomaly threshold, so no class labels or intervals are reported (same rule as the training notebook).", small)]
    S += [Paragraph("3. Suspicious intervals", H2)]
    if result.intervals:
        rows = [["#", "Start", "End", "Dur. (s)", "Peak time", "Peak score", "Mean score"]] + [
            [str(i["id"]), fmt_time(i["start"]), fmt_time(i["end"]), f"{i['duration']:.1f}", fmt_time(i["peak_time"]), f"{i['peak_score']:.3f}", f"{i['mean_score']:.3f}"] for i in result.intervals]
        S += [table(rows, [1 * cm, 2.4 * cm, 2.4 * cm, 2.2 * cm, 2.6 * cm, 2.6 * cm, 2.6 * cm])]
    else:
        S += [Paragraph("No interval exceeded the frame threshold (smoothed score), or the video was not flagged anomalous.", body)]
    S += [KeepTogether([Paragraph("4. Temporal analysis", H2), _img(timeline_png(result), 16.5)])]
    if result.gradcam:
        S += [PageBreak(), Paragraph("5. Explainability (Grad-CAM)", H2),
              Paragraph("Heatmaps show the patch regions whose activations (DINOv3 hidden-state -2) most increased the selected model score for that frame. They are an attribution aid, not proof of causation.", small)]
        for g in result.gradcam:
            heat, ov = heatmap_overlay(g["frame"], g["cam"])
            fig, ax = plt.subplots(1, 3, figsize=(10, 3.2))
            for a, im, tt in zip(ax, (g["frame"], heat, ov), ("frame", "Grad-CAM", "overlay")):
                a.imshow(im); a.set_title(tt, fontsize=8); a.axis("off")
            fig.tight_layout()
            cap = f"t = {fmt_time(g['timestamp'])} (native frame {g['native_frame']}) | frame score {g['frame_score']:.3f} | target: {g['target']} | method: {g['method']}"
            S += [KeepTogether([Paragraph(cap, small), _img(_png(fig, 130), 16.5), Spacer(1, 6)])]
    n = 6 if result.gradcam else 5
    S += [Paragraph(f"{n}. Model and thresholds", H2), table([
        ["Backbone", f"{C.MODEL_ID} (frozen, CLS token, 768-d)"], ["Sampling", f"{C.SAMPLING_FPS} FPS, window {C.WINDOW_SIZE}, stride {C.STRIDE}, input {C.INPUT_SIZE}x{C.INPUT_SIZE}"],
        ["Video threshold", f"{C.VIDEO_THRESHOLD} (validation max-F1, from notebook)"], ["Frame threshold", f"{C.FRAME_THRESHOLD:.4f} (0.95 quantile of validation-normal smoothed frame scores)"],
        ["Post-processing", f"smooth {C.SMOOTH_SEC}s, merge gap {C.MERGE_GAP_SEC}s, min duration {C.MIN_DUR_SEC}s, gated by video score"]], [4 * cm, 13 * cm], header=False)]
    S += [Paragraph("Reference performance (copied from the training notebook, UCF-Crime official test split, 290 videos)", small),
          table([["Metric", "Value"]] + [[k, f"{x:.4f}"] for k, x in C.NOTEBOOK_TEST_METRICS.items()], [11 * cm, 3 * cm])]
    S += [Paragraph("Limitations", H2)] + [Paragraph("&bull; " + l, body) for l in C.LIMITATIONS]
    doc.build(S); return buf.getvalue()
