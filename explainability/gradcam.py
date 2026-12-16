"""Grad-CAM for the frozen DINOv3 backbone + temporal model: port of notebook cell 25 (DinoGradCAM).

Method (unchanged from the notebook): the selected frame is re-embedded with gradients enabled; its CLS embedding
replaces the cached embedding at position `pos` of the window's cached 32-frame sequence; the complete temporal
model is run; the chosen score (anomaly logit, or predicted specific-class logit) is back-propagated to
hidden_states[-2] of the backbone; CLS + 4 register tokens are dropped; the 14x14 patch grid is weighted by the
channel-averaged gradient (classic Grad-CAM), ReLU'd, upsampled and min-max normalised.

Documented deviation: the notebook passes an all-True frame-validity mask; here the real mask of the window is
used so that the explained score equals the score the app actually produced (identical except for videos < 16 s)."""
from __future__ import annotations
import contextlib
import numpy as np
import torch
import torch.nn.functional as F
import config as C
from utils import temporal as T
from utils.video_processing import read_native_frames


@contextlib.contextmanager
def no_cudnn():
    with torch.backends.cudnn.flags(enabled=False):   # cuDNN RNN backward needs train mode; plain kernels work in eval
        yield


class DinoGradCAM:
    def __init__(self, backbone, temporal_model, extractor, target_layer=-2):
        self.bb, self.tm, self.ex, self.layer = backbone, temporal_model, extractor, target_layer
        self.dev = extractor.device
        c = backbone.config; self.R = int(getattr(c, "num_register_tokens", 0)); self.P = c.patch_size; self.g = C.INPUT_SIZE // self.P
        self.bb.eval(); self.tm.eval()
        assert all(not p.requires_grad for p in self.bb.parameters()), "DINOv3 must stay frozen"

    def _frame_tensor(self, rgb):
        return self.ex.preprocess_tensor(torch.from_numpy(rgb)[None])

    def explain(self, rgb_frame, ctx_feats, valid, pos, target="anomaly", method="gradcam"):
        H, W = rgb_frame.shape[:2]
        x = self._frame_tensor(rgb_frame).requires_grad_(True)
        with torch.enable_grad(), no_cudnn():
            out = self.bb(pixel_values=x, output_hidden_states=True)
            hs = out.hidden_states[self.layer]; hs.retain_grad()
            emb = out.last_hidden_state[:, 0]
            ctx = ctx_feats.to(self.dev).float()
            seq = torch.cat([ctx[:pos], emb, ctx[pos + 1:]], 0)
            Tn = seq.shape[0]
            res = self.tm(seq[None, None], valid.to(self.dev).view(1, 1, Tn), torch.ones(1, 1, dtype=torch.bool, device=self.dev))
            if target == "anomaly":
                score = res["video_logit"][0]
            else:
                sl = res["spec_logits"][0]; score = sl[sl.argmax()]
            self.tm.zero_grad(set_to_none=True); self.bb.zero_grad(set_to_none=True); score.backward()
        grads = hs.grad
        checks = dict(hidden_state_shape=tuple(hs.shape), register_tokens=self.R, patch_tokens=hs.shape[1] - 1 - self.R,
                      patch_grid=(self.g, self.g), grad_available=grads is not None, score=float(score.detach()))
        assert checks["patch_tokens"] == self.g ** 2, f"unexpected token layout {checks}"
        assert grads is not None and torch.isfinite(grads).all() and grads.abs().sum() > 0, "no usable gradient reached the patch tokens"
        A = hs.detach()[0, 1 + self.R:]; G = grads[0, 1 + self.R:]
        if method == "gradcam":
            cam = torch.relu((G.mean(0, keepdim=True) * A).sum(-1))
        elif method == "gradxact":
            cam = torch.relu((G * A).sum(-1))
        else:
            raise ValueError(method)
        cam = cam.reshape(1, 1, self.g, self.g)
        cam224 = F.interpolate(cam, size=(C.INPUT_SIZE, C.INPUT_SIZE), mode="bilinear", align_corners=False)
        full = F.interpolate(cam224, size=(H, W), mode="bilinear", align_corners=False)[0, 0]
        full = (full - full.min()) / (full.max() - full.min() + 1e-8)
        checks.update(cam_nonzero=bool(cam.max() > 0),
                      emb_cos_to_cached=float(F.cosine_similarity(emb.detach(), ctx[pos][None]).item()))
        return dict(cam=full.cpu().numpy(), cam_grid=cam[0, 0].cpu().numpy(), checks=checks, score=float(score.detach()))

    @torch.no_grad()
    def deletion_check(self, rgb_frame, ctx_feats, valid, pos, cam_grid, frac=0.25, seed=0):
        """Sanity check: grey-out top-CAM patches vs random patches and compare anomaly-logit drops."""
        x0 = self._frame_tensor(rgb_frame); n = self.g ** 2; k = int(frac * n); rng = np.random.default_rng(seed)
        ctx = ctx_feats.to(self.dev).float(); v = valid.to(self.dev)

        def logit_of(x):
            emb = self.bb(pixel_values=x).last_hidden_state[:, 0]
            seq = torch.cat([ctx[:pos], emb, ctx[pos + 1:]], 0)[None, None]
            return self.tm(seq, v.view(1, 1, -1), torch.ones(1, 1, dtype=torch.bool, device=self.dev))["video_logit"].item()

        def mask_patches(idx):
            x = x0.clone()
            for i in idx:
                r, c = divmod(int(i), self.g); x[:, :, r * self.P:(r + 1) * self.P, c * self.P:(c + 1) * self.P] = 0.0
            return x

        base = logit_of(x0); top = np.argsort(-cam_grid.reshape(-1))[:k]; rnd = rng.choice(n, k, replace=False)
        return dict(base=base, drop_top=base - logit_of(mask_patches(top)), drop_random=base - logit_of(mask_patches(rnd)))


def explain_frame_of_result(engine: DinoGradCAM, result, k: int, target="anomaly", method="gradcam", run_deletion=False):
    """k = index of the sampled frame. Mirrors notebook explain_selected()."""
    starts, idx, valid = T.make_window_index(len(result.features), C.WINDOW_SIZE, C.STRIDE)
    cont = [w for w, s in enumerate(starts) if s <= k < s + C.WINDOW_SIZE]
    w = max(cont, key=lambda i: result.win_prob[i])          # window contributing most to this frame's score
    pos = int(k - starts[w])
    ctx = torch.from_numpy(result.features[idx[w]].astype(np.float32))
    vmask = torch.from_numpy(valid[w])
    nat = int(result.frame_idx[k]); ts = float(result.timestamps[k])
    frame = read_native_frames(result.video["path"], [nat]).get(nat)
    if frame is None:
        raise RuntimeError(f"Could not re-decode native frame {nat}.")
    res = engine.explain(frame, ctx, vmask, pos, target=target, method=method)
    rec = dict(frame_k=int(k), native_frame=nat, timestamp=ts, window=int(w), pos_in_window=pos,
               frame_score=float(result.frame_scores[k]), window_score=float(result.win_prob[w]),
               target=target, method=method, frame=frame, cam=res["cam"], checks=res["checks"], score=res["score"])
    if run_deletion:
        rec["deletion"] = engine.deletion_check(frame, ctx, vmask, pos, res["cam_grid"])
    return rec
