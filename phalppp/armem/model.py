"""Identity-memory readers for PHALP++'s memory stage : hand-set statistics vs attention over the bank vs
autoregressive compact states.

Every model scores one (candidate identity memory, query detection) pair with a logit; a decision groups the pairs of one
query (plus a learned NEW option for the decision-level loss).  Inputs come from seqdata.py:

  hand    HAND_FEATS: PHALP++'s max / top-3 / mean over the re-simulated bank, appearance max, gap, cut flag, last-box IoU ...
  bank    typed tokens of the re-simulated bank: face entries (cosine, qualities, age, size ratio, same shot), appearance
          entries (cosine, age, same shot) and a geometry / time / query state token                 -> BankAttnScorer
  stream  the history's observation sequence (PCA-128 face, PCA-96 appearance, quality, size, frontalness, dt, cut flag);
          the state is query independent and can be carried online by the track                      -> StreamGRU / StreamEMA

Losses: per-pair BCE (--loss bce) or the decision-level cross-entropy over [candidates, NEW] (--loss ce, MOTIP-style
ID prediction: the assignment is in the loop, several histories of the same identity count as one correct set).
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence

from .seqdata import APPE_TOK, FACE_TOK, HAND_FEATS, STATE_TOK, STREAM_TOK


# --------------------------------------------------------------------------- (a) hand-set statistics
class HandScorer(nn.Module):
    """Logistic regression (hidden=0) or a 2-layer MLP on the hand-set bank statistics (+ the state token)."""

    def __init__(self, hidden: int = 0, use_state: bool = True):
        super().__init__()
        d_in = len(HAND_FEATS) + (STATE_TOK if use_state else 0)
        self.use_state = use_state
        self.norm = nn.BatchNorm1d(d_in, affine=False)
        self.net = nn.Linear(d_in, 1) if hidden <= 0 else nn.Sequential(nn.Linear(d_in, hidden), nn.GELU(), nn.Dropout(0.1), nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 1))

    def forward(self, b):
        x = torch.cat([b["hand"], b["state"]], -1) if self.use_state else b["hand"]
        return self.net(self.norm(x)).squeeze(-1)


# --------------------------------------------------------------------------- (a) attention over the bank
class BankAttnScorer(nn.Module):
    """Transformer encoder over [CLS, state, face entries..., appearance entries...] with type embeddings; CLS -> logit."""

    def __init__(self, d: int = 64, layers: int = 2, heads: int = 4, dropout: float = 0.1, use_appe: bool = True):
        super().__init__()
        self.d, self.use_appe = d, use_appe
        self.f_in = nn.Sequential(nn.Linear(FACE_TOK, d), nn.GELU(), nn.Linear(d, d))
        self.a_in = nn.Sequential(nn.Linear(APPE_TOK, d), nn.GELU(), nn.Linear(d, d))
        self.s_in = nn.Sequential(nn.Linear(STATE_TOK, d), nn.GELU(), nn.Linear(d, d))
        self.typ = nn.Embedding(4, d)
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        layer = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout, activation="gelu", batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers)
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))

    def forward(self, b):
        S = b["state"]; B = S.shape[0]; dev = S.device
        toks = [self.cls.expand(B, 1, self.d) + self.typ.weight[0], (self.s_in(S) + self.typ.weight[1])[:, None],
                self.f_in(b["face"]) + self.typ.weight[2]]
        masks = [torch.ones(B, 2, dtype=torch.bool, device=dev), b["face_mask"]]
        if self.use_appe:
            toks.append(self.a_in(b["appe"]) + self.typ.weight[3]); masks.append(b["appe_mask"])
        x = torch.cat(toks, 1); valid = torch.cat(masks, 1)
        h = self.enc(x, src_key_padding_mask=~valid)
        return self.head(h[:, 0]).squeeze(-1)


# --------------------------------------------------------------------------- (b) autoregressive states
class StreamGRUScorer(nn.Module):
    """GRU over the observation stream of a history (query independent state h); score = MLP([h, e_q, h * e_q, state])."""

    def __init__(self, d: int = 96, dropout: float = 0.1):
        super().__init__()
        self.obs_in = nn.Sequential(nn.Linear(STREAM_TOK, d), nn.GELU(), nn.Dropout(dropout))
        self.gru = nn.GRU(d, d, batch_first=True)
        self.q_in = nn.Sequential(nn.Linear(STREAM_TOK, d), nn.GELU())
        self.s_in = nn.Sequential(nn.Linear(STATE_TOK, d), nn.GELU())
        self.head = nn.Sequential(nn.Linear(4 * d, d), nn.GELU(), nn.Dropout(dropout), nn.Linear(d, 1))

    def state(self, X, L):
        packed = pack_padded_sequence(self.obs_in(X), L.cpu().clamp(min=1), batch_first=True, enforce_sorted=False)
        _, h = self.gru(packed)
        return h[-1]

    def step(self, h, x):
        """Online update of one state with one observation token (x: (STREAM_TOK,))."""
        _, h2 = self.gru(self.obs_in(x.view(1, 1, -1)), h.view(1, 1, -1))
        return h2.view(-1)

    def forward(self, b, h=None):
        h = self.state(b["stream"], b["stream_len"]) if h is None else h
        e = self.q_in(b["query"])
        return self.head(torch.cat([h, e, h * e, self.s_in(b["state"])], -1)).squeeze(-1)


class StreamEMAScorer(nn.Module):
    """Learned write gate over the raw (PCA) embeddings: face and appearance prototypes p <- norm((1 - g) p + g x), with
    g = sigmoid(MLP(quality, size, frontalness, cosine to the current prototype, dt, first flag)); score from the cosines
    of the prototypes to the query (plus the state token).  A single-vector memory with a learned EMA (GHOST-style) --
    the cheapest autoregressive memory, and interpretable."""

    FD, AD = 128, 96

    def __init__(self, hidden: int = 32):
        super().__init__()
        self.gate_f = nn.Sequential(nn.Linear(7, hidden), nn.GELU(), nn.Linear(hidden, 1))
        self.gate_a = nn.Sequential(nn.Linear(4, hidden), nn.GELU(), nn.Linear(hidden, 1))
        self.head = nn.Sequential(nn.Linear(6 + STATE_TOK, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 1))

    @staticmethod
    def _split(x):
        f, a, rest = x[..., :StreamEMAScorer.FD], x[..., StreamEMAScorer.FD:StreamEMAScorer.FD + StreamEMAScorer.AD], x[..., StreamEMAScorer.FD + StreamEMAScorer.AD:]
        return F.normalize(f, dim=-1), F.normalize(a, dim=-1), rest   # rest: has_face, face_q, size, frontal, log dt, cut, conf

    def init_state(self, B, dev):
        return {"pf": torch.zeros(B, self.FD, device=dev), "nf": torch.zeros(B, device=dev), "pa": torch.zeros(B, self.AD, device=dev), "na": torch.zeros(B, device=dev)}

    def step(self, st, x):
        """One observation (B, STREAM_TOK) -> updated prototypes."""
        f, a, r = self._split(x)
        has_f = r[..., 0] > 0.5
        cos_f = (st["pf"] * f).sum(-1)
        first_f = (st["nf"] == 0).float()
        gf = torch.sigmoid(self.gate_f(torch.stack([r[..., 1], r[..., 2], r[..., 3], cos_f * (1 - first_f), r[..., 4], first_f, r[..., 6]], -1)).squeeze(-1))
        gf = torch.where(has_f, torch.maximum(gf, first_f), torch.zeros_like(gf))
        pf = F.normalize((1 - gf)[:, None] * st["pf"] + gf[:, None] * f, dim=-1)
        cos_a = (st["pa"] * a).sum(-1); first_a = (st["na"] == 0).float()
        ga = torch.sigmoid(self.gate_a(torch.stack([cos_a * (1 - first_a), r[..., 4], first_a, r[..., 6]], -1)).squeeze(-1))
        ga = torch.maximum(ga, first_a)
        pa = F.normalize((1 - ga)[:, None] * st["pa"] + ga[:, None] * a, dim=-1)
        return {"pf": pf, "nf": st["nf"] + has_f.float(), "pa": pa, "na": st["na"] + 1}

    def state(self, X, L):
        B, Lmax, _ = X.shape
        st = self.init_state(B, X.device)
        for i in range(Lmax):
            alive = (L > i).float()
            new = self.step(st, X[:, i])
            st = {k: alive[:, None] * new[k] + (1 - alive[:, None]) * st[k] if new[k].dim() == 2 else alive * new[k] + (1 - alive) * st[k] for k in st}
        return st

    def score(self, st, Q, S):
        fq, aq, rq = self._split(Q)
        has_both = ((st["nf"] > 0) & (rq[..., 0] > 0.5)).float()
        cf = (st["pf"] * fq).sum(-1) * has_both
        ca = (st["pa"] * aq).sum(-1)
        x = torch.cat([torch.stack([cf, has_both, ca, torch.log1p(st["nf"]) / 4.0, torch.log1p(st["na"]) / 6.0, rq[..., 1]], -1), S], -1)
        return self.head(x).squeeze(-1)

    def forward(self, b, st=None):
        st = self.state(b["stream"], b["stream_len"]) if st is None else st
        return self.score(st, b["query"], b["state"])


MODELS = {"hand_lr": lambda **k: HandScorer(0), "hand_mlp": lambda **k: HandScorer(64), "bank_attn": lambda **k: BankAttnScorer(**k),
          "bank_attn_noappe": lambda **k: BankAttnScorer(use_appe=False, **k), "stream_gru": lambda **k: StreamGRUScorer(**k),
          "stream_ema": lambda **k: StreamEMAScorer(**k)}
NEEDS = {"hand_lr": ("hand",), "hand_mlp": ("hand",), "bank_attn": ("bank",), "bank_attn_noappe": ("bank",), "stream_gru": ("stream",), "stream_ema": ("stream",)}


class NewHead(nn.Module):
    """Logit of the NEW option of a decision from the query's state-independent features (face quality, has face, cut)."""

    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(4, 1)
        nn.init.zeros_(self.lin.weight)

    def forward(self, qfeat):
        return self.lin(qfeat).squeeze(-1)


# --------------------------------------------------------------------------- losses
def pair_bce(logit, y, pos_weight: float = 1.0):
    m = y >= 0
    if m.sum() == 0:
        return logit.sum() * 0.0
    w = torch.where(y[m] == 1, torch.full_like(logit[m], pos_weight), torch.ones_like(logit[m]))
    return F.binary_cross_entropy_with_logits(logit[m], y[m].float(), weight=w)


def decision_ce(logit, y, group, new_logit):
    """Cross-entropy over [candidates, NEW] per decision; the target set = every candidate labelled 1 (or NEW if none);
    candidates with unknown labels (-1) are dropped from the softmax."""
    G = new_logit.shape[0]
    known = y >= 0
    # pad to (G, Cmax)
    order = torch.argsort(group, stable=True); g = group[order]; lg = logit[order]; yy = y[order]; kn = known[order]
    counts = torch.bincount(g, minlength=G); Cmax = int(counts.max().item()) if len(counts) else 0
    start = torch.cumsum(counts, 0) - counts
    pos_in_group = torch.arange(len(g), device=g.device) - start[g]
    M = torch.full((G, Cmax + 1), -1e4, device=logit.device); M[:, Cmax] = new_logit
    T = torch.zeros((G, Cmax + 1), dtype=torch.bool, device=logit.device)
    M[g, pos_in_group] = torch.where(kn, lg, torch.full_like(lg, -1e4))
    T[g, pos_in_group] = (yy == 1) & kn
    has_pos = T.any(1); T[:, Cmax] = ~has_pos
    logZ = torch.logsumexp(M, 1)
    logN = torch.logsumexp(torch.where(T, M, torch.full_like(M, -1e4)), 1)
    return (logZ - logN).mean()
