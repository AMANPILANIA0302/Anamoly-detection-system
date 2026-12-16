"""DINOv3 feature extraction, mirroring notebook cells 9-10: resize to 224x224 (bilinear, antialias, no crop),
ImageNet mean/std from the HF processor, CLS token of last_hidden_state, fp16 autocast on CUDA, stored as fp16."""
from __future__ import annotations
import time
import numpy as np
import torch
import torch.nn.functional as F
import config as C
from utils.video_processing import iter_sampled_frames, VideoError


def load_backbone(device, model_id: str = C.MODEL_ID, token: str | None = None):
    import transformers
    try:
        backbone = transformers.AutoModel.from_pretrained(model_id, token=token)
        processor = transformers.AutoImageProcessor.from_pretrained(model_id, token=token)
    except Exception as e:
        msg = str(e).lower()
        hint = ""
        if any(s in msg for s in ("401", "403", "gated", "restricted", "token", "authorized")):
            hint = " Accept the licence on the model page and set HF_TOKEN (see README)."
        elif "model type" in msg and "dinov3" in msg:
            hint = f" transformers {transformers.__version__} is too old for DINOv3: pip install -U 'transformers>=4.56'."
        raise RuntimeError(f"Could not load {model_id}: {type(e).__name__}.{hint}") from e
    backbone.eval().requires_grad_(False)
    cfg = backbone.config
    assert cfg.hidden_size == C.FEAT_DIM and cfg.patch_size == C.PATCH_SIZE, "not a ViT-B/16 with 768-d features"
    assert int(getattr(cfg, "num_register_tokens", 0)) == C.NUM_REGISTER_TOKENS, "unexpected register-token count"
    assert all(not p.requires_grad for p in backbone.parameters()), "backbone must be frozen"
    return backbone.to(device), processor


class DinoV3FeatureExtractor:
    def __init__(self, backbone, processor, device):
        self.bb, self.device = backbone, device
        self.mean = torch.tensor(processor.image_mean, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(processor.image_std, device=device).view(1, 3, 1, 1)

    def preprocess_tensor(self, rgb_uint8_batch_nhwc3: torch.Tensor):
        x = rgb_uint8_batch_nhwc3.to(self.device).permute(0, 3, 1, 2).float() / 255.0
        x = F.interpolate(x, size=(C.INPUT_SIZE, C.INPUT_SIZE), mode="bilinear", antialias=True, align_corners=False)
        return (x - self.mean) / self.std

    def preprocess_frames(self, frames_uint8):
        return self.preprocess_tensor(torch.from_numpy(np.stack(frames_uint8)))

    @torch.no_grad()
    def embed_batch(self, frames_uint8):
        x = self.preprocess_frames(frames_uint8)
        with torch.autocast("cuda", dtype=torch.float16, enabled=(self.device.type == "cuda")):
            emb = self.bb(pixel_values=x).last_hidden_state[:, 0]
        emb = emb.float()
        if not torch.isfinite(emb).all():
            emb = self.bb(pixel_values=x).last_hidden_state[:, 0].float()      # fp32 fallback (as in notebook)
        return emb

    def extract_video(self, path, native_fps, expected_samples=None, progress_cb=None):
        """Returns dict(features fp16 [N,768], frame_idx [N], timestamps [N], seconds)."""
        t0 = time.time(); feats, fidx, ts, buf = [], [], [], []

        def flush():
            if buf:
                feats.append(self.embed_batch(buf).half().cpu().numpy()); buf.clear()
                if progress_cb and expected_samples:
                    progress_cb(min(1.0, len(fidx) / expected_samples))

        for k, i, t, rgb in iter_sampled_frames(path, C.SAMPLING_FPS, native_fps):
            buf.append(rgb); fidx.append(i); ts.append(t)
            if len(buf) >= C.EXTRACT_BATCH:
                flush()
        flush()
        if not feats:
            raise VideoError("No frames could be decoded from this video.")
        arr = np.concatenate(feats)
        assert arr.shape == (len(fidx), C.FEAT_DIM)
        return dict(features=arr, frame_idx=np.array(fidx), timestamps=np.array(ts), seconds=time.time() - t0)
