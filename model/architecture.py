"""Exact re-implementation of the notebook's temporal model (cells 13-15). No components added or changed."""
import torch
import torch.nn as nn


class TemporalAttention(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, hidden), nn.Tanh(), nn.Linear(hidden, 1))

    def forward(self, x, valid):                       # x [N,T,D], valid [N,T]
        s = self.net(x).squeeze(-1).float().masked_fill(~valid, -1e4)
        a = torch.softmax(s, dim=-1)
        return (a.unsqueeze(-1).to(x.dtype) * x).sum(1), a


class WindowEncoder(nn.Module):
    def __init__(self, in_dim=768, proj_dim=256, hidden=128, attn_hidden=128, dropout=0.3):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(in_dim, proj_dim), nn.LayerNorm(proj_dim), nn.GELU(), nn.Dropout(dropout))
        self.lstm = nn.LSTM(proj_dim, hidden, batch_first=True, bidirectional=True)
        self.attn = TemporalAttention(2 * hidden, attn_hidden)
        self.out_dim = 2 * hidden

    def forward(self, x, valid):
        h, _ = self.lstm(self.proj(x))
        return self.attn(h, valid)


def mil_pool(logits, mask, mode="topk", ratio=0.2, r=5.0):
    """logits [B,W], mask [B,W] bool. Returns video_logit [B], weights [B,W]."""
    logits = logits.float(); B, W = logits.shape
    n = mask.sum(1).clamp(min=1)
    masked = logits.masked_fill(~mask, -1e9)
    if mode in ("topk", "max"):
        K = torch.ones_like(n) if mode == "max" else torch.clamp(torch.ceil(ratio * n.double() - 1e-6).long(), min=1)
        order = masked.argsort(dim=1, descending=True)
        sel_sorted = (torch.arange(W, device=logits.device)[None] < K[:, None]).float()
        weights = torch.zeros_like(logits).scatter(1, order, sel_sorted) / K[:, None].float()
        video_logit = (weights * logits).sum(1)
    elif mode == "lse":
        weights = torch.softmax(r * masked, dim=1)
        video_logit = (torch.logsumexp(r * masked, dim=1) - torch.log(n.float())) / r
    else:
        raise ValueError(mode)
    return video_logit, weights


class HierMILModel(nn.Module):
    def __init__(self, in_dim=768, proj_dim=256, hidden=128, attn_hidden=128, dropout=0.3, n_parent=5, n_spec=13,
                 pooling="topk", topk_ratio=0.2, lse_r=5.0):
        super().__init__()
        self.encoder = WindowEncoder(in_dim, proj_dim, hidden, attn_hidden, dropout)
        d = self.encoder.out_dim
        self.window_head = nn.Linear(d, 1)
        self.parent_head = nn.Sequential(nn.Dropout(dropout), nn.Linear(d, n_parent))
        self.spec_head = nn.Sequential(nn.Dropout(dropout), nn.Linear(d, n_spec))
        self.pooling, self.topk_ratio, self.lse_r = pooling, topk_ratio, lse_r

    def encode_windows(self, feats, fvalid, wmask):
        B, W, T, D = feats.shape
        emb, attn = self.encoder(feats[wmask].float(), fvalid[wmask])
        emb_full = torch.zeros(B, W, emb.shape[-1], device=emb.device, dtype=emb.dtype); emb_full[wmask] = emb
        attn_full = torch.zeros(B, W, T, device=emb.device, dtype=attn.dtype); attn_full[wmask] = attn
        return emb_full, attn_full

    def forward(self, feats, fvalid, wmask):
        emb, attn = self.encode_windows(feats, fvalid, wmask)
        win_logit = self.window_head(emb).squeeze(-1)
        video_logit, w = mil_pool(win_logit, wmask, self.pooling, self.topk_ratio, self.lse_r)
        video_repr = torch.einsum("bw,bwd->bd", w.to(emb.dtype), emb)
        return dict(win_logit=win_logit, video_logit=video_logit, parent_logits=self.parent_head(video_repr),
                    spec_logits=self.spec_head(video_repr), pool_weights=w, win_emb=emb, attn=attn)


def build_model_from_checkpoint(ck: dict) -> HierMILModel:
    """Mirror of notebook build_model(hp): pooling comes from ck['hp']; all other values from ck['cfg']."""
    cfg, hp = ck["cfg"], ck["hp"]
    return HierMILModel(cfg["feat_dim"], cfg["proj_dim"], cfg["lstm_hidden"], cfg["attn_hidden"], cfg["dropout"],
                        len(ck["parent_classes"]), len(ck["spec_classes"]), hp["pooling"], cfg["topk_ratio"], cfg["lse_r"])
