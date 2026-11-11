"""Online use of the identity-memory readers inside PHALP++.

``ARMemScorer`` is LearnedScorer-compatible for the memory stage: ``models = {"mem": ...}``, ``thresholds``, and
``prob_matrix("mem", rows)`` where every row dict carries the raw objects (track, detection data, detection face /
appearance embeddings) that ``ARMemTracker._mem_feats_matrix`` adds next to learned_assoc.mem_features' hand features.
The scorer rebuilds exactly the tokens of seqdata.py from the live track (its memory bank entries, hit count, last
update, last box) and the detection, so a model trained offline on re-simulated banks sees the same inputs online.

Stream (autoregressive) models keep a per-track state: ``ARMemTrack._memory_update_from`` feeds every admitted
observation to ``scorer.step`` (GRU hidden state or EMA prototypes), absorbed tracks inherit the older identity's state.

Config (phalppp/tracker/config.py ``armem.*``): model path, prob = softmax | sigmoid (decision-level softmax over
[candidates, NEW] per detection, or the per-pair sigmoid), p_cut / p_reid acceptance, mode = replace | rank | gate.
"""
from __future__ import annotations

import bisect, logging, os
from typing import Dict, List

import numpy as np
import torch

from phalppp.paths import APPE_PCA, resolve_weight
from . import seqdata as S
from .model import MODELS, NEEDS, NewHead
from .pca import AppePCA

log = logging.getLogger(__name__)
# Sensitivity study only: ARMEM_TAU_FACE_CUT / ARMEM_TAU_FACE_REID / ARMEM_TAU_APPE_CUT move the rule thresholds of the gate
# (the reader's input keeps the trained rule definition).  Unset = the released behaviour.
_SENS = {k: float(os.environ[e]) for k, e in (("cut", "ARMEM_TAU_FACE_CUT"), ("reid", "ARMEM_TAU_FACE_REID"), ("appe", "ARMEM_TAU_APPE_CUT")) if os.environ.get(e)}
S_RULE_ACCEPT = -0.9                                                   # seqdata rule score: face accepted >= 0, appearance fallback in [-1, -0.5]


def _unit(x):
    x = np.asarray(x, np.float32); n = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(n, 1e-8)


def _find_basis(explicit, stored, ckpt_path, fallback):
    """PCA basis path: the config value, else the path stored in the checkpoint, else a file of that name next to the
    checkpoint, else the default under $PHALPPP_CACHE."""
    cands = [resolve_weight(explicit)] if explicit else []
    if stored:
        cands += [stored, os.path.join(os.path.dirname(os.path.abspath(ckpt_path)), os.path.basename(stored))]
    cands.append(fallback)
    return next((c for c in cands if c and os.path.isfile(c)), cands[0])


class ARMemScorer:
    def __init__(self, ckpt_path: str, prob: str = "softmax", device: str = "cpu", p_cut=None, p_reid=None, mode: str = "replace", drop: str = "",
                 mode_reid: str = "", reid_appe_gate: float = 0.0, appe_pca: str = None):
        ckpt_path = resolve_weight(ckpt_path)
        if not os.path.isfile(ckpt_path):
            raise FileNotFoundError(f"armem.model: {ckpt_path} not found; run `python scripts/download_weights.py`")
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        self.mode = str(mode)
        self.mode_reid = str(mode_reid or mode)            # hybrid: e.g. rank at cuts, replace at within-shot re-ids
        self.reid_appe_gate = float(reid_appe_gate or 0.0)  # >0: rank gate also admits re-id candidates on CLIP-ReID appearance >= this
        self.drop = {m.strip() for m in str(drop or "").replace("+", ",").split(",") if m.strip()}   # test-time modality ablation: "face", "appe", "face+appe"
        assert self.drop <= {"face", "appe"}, f"armem.drop: unknown modality in {drop!r}"
        self.type = str(ck["type"]); self.need = NEEDS[self.type]
        self.model = MODELS[self.type](); self.model.load_state_dict(ck["state_dict"]); self.model.eval()
        self.new_head = NewHead(); self.new_head.load_state_dict(ck["new_head"]); self.new_head.eval()
        self.device = torch.device(device); self.model.to(self.device); self.new_head.to(self.device)
        self.prob_kind = prob
        tau = float(ck.get("tau", 0.5))
        self.thresholds = {"cut": float(p_cut) if p_cut is not None else tau, "reid": float(p_reid) if p_reid is not None else tau}
        self.models = {"mem": self.model}                                # LearnedTracker._use("mem") -> True; intra / merge stay fixed
        self.feats = {}
        self.face_pca = S.FacePCA(_find_basis(None, ck.get("face_pca"), ckpt_path, S.FACE_PCA_PATH))
        self.appe_pca = AppePCA(_find_basis(appe_pca, ck.get("appe_pca"), ckpt_path, APPE_PCA))
        if not self.appe_pca.ready() or (self.type.startswith("stream") and not self.face_pca.ready()):
            raise RuntimeError(f"armem: PCA basis missing (appearance: {self.appe_pca.path}, face: {self.face_pca.path})")
        torch.set_num_threads(2)

    # ---- helpers ------------------------------------------------------------
    def appe_vec(self, appe):
        """HMAR (4096) or any memory appearance -> normalised PCA-96 vector (zero if unavailable)."""
        if appe is None:
            return np.zeros(96, np.float32)
        a = np.asarray(appe, np.float32).reshape(-1)
        if a.size == self.appe_pca.W.shape[0]:
            return _unit(self.appe_pca(a[None]))[0]
        # A size mismatch means the checkpoint's appearance basis (HMAR 4096 / CLIP-ReID 1280) does not match the tracker's
        # memory appearance (appearance.name): the reader then runs WITHOUT appearance.  Logged loudly once per run.
        if not getattr(self, "_appe_mismatch_logged", False):
            logging.getLogger("armem").error(f"APPEARANCE MISMATCH: vector size {a.size} but the reader's PCA expects {self.appe_pca.W.shape[0]} "
                                             f"({self.appe_pca.path}) -- the reader runs WITHOUT appearance in this run")
            self._appe_mismatch_logged = True
        return np.zeros(96, np.float32)

    def obs_token(self, face_emb, face_q, face_size, frontal, appe, dt_prev, cut_between, conf):
        """Observation token for the stream models (seqdata.stream_tokens layout)."""
        has = face_emb is not None and face_q > 0
        f = self.face_pca(_unit(face_emb)[None])[0] if has else np.zeros(S.FACE_PCA_DIM, np.float32)
        return np.concatenate([f, self.appe_vec(appe), [float(has), float(face_q), min(float(face_size), 200.0) / 200.0, float(frontal),
                                                        np.log1p(max(0, dt_prev)) / 8.0, float(cut_between), float(conf)]]).astype(np.float32)

    def step(self, state, tok):
        """Advance one track's autoregressive state with one observation token (GRU: (d,) tensor; EMA: dict of 1-D / 0-D tensors)."""
        if "stream" not in self.need:
            return None
        with torch.no_grad():
            x = torch.as_tensor(tok, device=self.device)
            if self.type == "stream_gru":
                h = torch.zeros(self.model.gru.hidden_size, device=self.device) if state is None else state
                return self.model.step(h, x)
            st = {k: v[0] for k, v in self.model.init_state(1, self.device).items()} if state is None else state
            new = self.model.step({k: v[None] for k, v in st.items()}, x[None])
            return {k: v[0] for k, v in new.items()}

    def _forward(self, b):
        if "stream" not in self.need:
            return self.model(b)
        m = self.model; dev = self.device; states = b["_states"]
        if self.type == "stream_gru":
            h = torch.stack([torch.zeros(m.gru.hidden_size, device=dev) if s is None else s for s in states])
            e = m.q_in(b["query"])
            return m.head(torch.cat([h, e, h * e, m.s_in(b["state"])], -1)).squeeze(-1)
        init = {k: v[0] for k, v in m.init_state(1, dev).items()}
        st = {k: torch.stack([(init if s is None else s)[k] for s in states]) for k in init}
        return m.score(st, b["query"], b["state"])

    # ---- the LearnedScorer interface ------------------------------------------
    def prob_matrix(self, stage: str, rows: List[List[dict]]) -> np.ndarray:
        n = len(rows); m = len(rows[0]) if n else 0
        if n == 0 or m == 0:
            return np.zeros((n, m), np.float32)
        pairs = [f for row in rows for f in row]
        b = self._batch(pairs)
        with torch.no_grad():
            logit = self._forward(b).view(n, m)
            if self.prob_kind == "sigmoid":
                p = torch.sigmoid(logit)
            else:
                nl = self.new_head(b["qfeat"].view(n, m, -1)[0])         # (m,) NEW logit per detection
                z = torch.cat([logit, nl[None]], 0)                       # (n + 1, m): softmax over the column = per detection
                p = torch.softmax(z, 0)[:n]
        p = p.cpu().numpy().astype(np.float32)
        rule = np.asarray([f["rule"] for row in rows for f in row], np.float32).reshape(n, m)
        is_cut = bool(rows[0][0]["_is_cut"]); tau = self.thresholds["cut" if is_cut else "reid"]
        mode = self.mode if is_cut else self.mode_reid
        if mode == "rank":                          # hand-set feasibility (PHALP++ rule), learned ranking
            p = np.where(rule > S_RULE_ACCEPT, p, 0.0)
        elif mode == "gate":                   # learned feasibility, hand-set ranking (face similarity, appearance below it)
            hand = np.where(rule >= 0, 0.5 + 0.5 * np.clip(rule, 0, 1), np.where(rule > S_RULE_ACCEPT, 0.25 + 0.25 * np.clip(rule + 1.0, 0, 1), 0.0))
            p = np.where(p >= tau, np.maximum(hand, tau), 0.0)
        return p.astype(np.float32)

    def _batch(self, pairs: List[dict]):
        P = len(pairs); dev = self.device
        state = np.zeros((P, S.STATE_TOK), np.float32); hand = np.zeros((P, len(S.HAND_FEATS)), np.float32); qfeat = np.zeros((P, 4), np.float32)
        face = np.zeros((P, S.FACE_CAP, S.FACE_TOK), np.float32); fmask = np.zeros((P, S.FACE_CAP), bool)
        appe = np.zeros((P, S.APPE_CAP, S.APPE_TOK), np.float32); amask = np.zeros((P, S.APPE_CAP), bool)
        stream_state = []; query = np.zeros((P, S.STREAM_TOK), np.float32)
        for i, f in enumerate(pairs):
            t = f["_track"]; dd = f["_det"]; now = int(f["_t"]); is_cut = bool(f["_is_cut"]); cuts = f["_cuts"]
            shot_of = lambda tt: bisect.bisect_right(cuts, int(tt))
            fq = 0.0 if "face" in self.drop else float(f["_face_q"]); has_fq = fq > 0 and f["_face"] is not None
            fqv = _unit(f["_face"]) if has_fq else None
            qsize = float(f["_face_size"]); ed = dd.get("extra_data") if isinstance(dd.get("extra_data"), dict) else {}
            frontal = float(ed.get("face_frontal", 0.0) or 0.0); conf = float(dd.get("conf", 1.0))
            bank = getattr(t, "memory", None)
            fe = bank.face.entries() if bank is not None and "face" not in self.drop else []
            ae = bank.appe.entries() if bank is not None and "appe" not in self.drop else []
            if fe:
                E = np.stack([e.emb for e in fe]); sims = E @ fqv if has_fq else np.zeros(len(fe), np.float32)
                sz = np.array([e.size_min for e in fe], np.float32)
                ratio = np.where((sz > 0) & (qsize > 0), np.minimum(sz, qsize) / np.maximum(np.maximum(sz, qsize), 1e-6), 0.5)
                F = np.stack([sims, [e.quality for e in fe], np.full(len(fe), fq), np.log1p(now - np.array([e.time for e in fe], np.float32)) / 8.0, ratio,
                              [float(shot_of(e.time) == shot_of(now)) for e in fe], np.full(len(fe), float(has_fq))], 1).astype(np.float32)[:S.FACE_CAP]
                face[i, :len(F)] = F; fmask[i, :len(F)] = True
            aq = self.appe_vec(None if "appe" in self.drop else f["_appe"])
            if ae:
                A_ = np.stack([_unit(self.appe_pca(np.stack([e.emb for e in ae]))) @ aq, np.log1p(now - np.array([e.time for e in ae], np.float32)) / 8.0,
                               [float(shot_of(e.time) == shot_of(now)) for e in ae]], 1).astype(np.float32)[:S.APPE_CAP]
                appe[i, :len(A_)] = A_; amask[i, :len(A_)] = True
            hist = t.track_data.get("history") if isinstance(getattr(t, "track_data", None), dict) else None
            last = hist[-1] if hist else None
            last_bbox = np.asarray(last["bbox"], np.float32) if last is not None else None
            last_z = float(np.asarray(last.get("camera", [0, 0, 0])).reshape(-1)[2]) if last is not None and last.get("camera") is not None else 0.0
            q_z = float(np.asarray(dd.get("camera", [0, 0, 0])).reshape(-1)[2]) if dd.get("camera") is not None else 0.0
            last_t = int(getattr(t, "last_update_t", now)); gap = max(1, now - last_t)
            state[i] = S.state_token(int(getattr(t, "hits", 1)), gap, is_cut, shot_of(last_t) == shot_of(now), last_bbox, last_z, dd["bbox"], q_z, fq, conf,
                                     len(fe), len(ae), qsize, frontal, has_fq)
            qfeat[i] = [fq, float(has_fq), float(is_cut), conf]
            # hand features of seqdata.hand_features (same definitions)
            h = dict(face_max=-1.0, face_top3=-1.0, face_mean=-1.0, face_q5max=-1.0, n_faces=float(len(fe)), appe_max=-1.0, appe_mean=-1.0, n_appe=float(len(ae)),
                     log_gap=float(state[i, 1]), is_cut=float(is_cut), iou_last=float(state[i, 4]), det_face_q=fq, same_shot=float(state[i, 3]), log_hist=float(state[i, 0]))
            if fe and has_fq:
                s = np.sort(sims)[::-1]; h["face_max"], h["face_top3"], h["face_mean"] = float(s[0]), float(s[:3].mean()), float(s.mean())
                q5 = np.argsort(-np.array([e.quality for e in fe]))[:5]; h["face_q5max"] = float(sims[q5].max())
            if ae:
                s = appe[i, :len(ae), 0]; h["appe_max"], h["appe_mean"] = float(s.max()), float(s.mean())
            tau_q = S.TAU_Q if is_cut else S.TAU_Q_REID; tau_f = S.TAU_FACE_CUT if is_cut else S.TAU_FACE_REID
            if fe and fq >= tau_q:
                h["rule"] = h["face_max"] if h["face_max"] >= tau_f else -2.0 + h["face_max"]
            elif is_cut and ae and h["appe_max"] >= S.TAU_APPE_CUT:
                h["rule"] = -1.0 + 0.5 * h["appe_max"]
            else:
                h["rule"] = -3.0
            hand[i] = [h[k] for k in S.HAND_FEATS]                      # the model's input keeps the trained rule definition
            gate = h["rule"]
            if _SENS:                                                   # sensitivity study (eval/sensitivity.py): only the gate moves
                g_tf = _SENS.get("cut" if is_cut else "reid", tau_f); g_ta = _SENS.get("appe", S.TAU_APPE_CUT)
                if fe and fq >= tau_q:
                    gate = h["face_max"] if h["face_max"] >= g_tf else -2.0 + h["face_max"]
                elif is_cut and ae and h["appe_max"] >= g_ta:
                    gate = -1.0 + 0.5 * h["appe_max"]
                else:
                    gate = -3.0
            if self.reid_appe_gate > 0 and not is_cut and gate <= S_RULE_ACCEPT and ae and h["appe_max"] >= self.reid_appe_gate:
                gate = -1.0 + 0.5 * h["appe_max"]                       # appearance door for within-shot re-ids (as at cuts)
            f["rule"] = gate
            if "stream" in self.need:
                stream_state.append(getattr(t, "armem_state", None))
                query[i] = self.obs_token(f["_face"] if has_fq else None, fq, qsize, frontal, f["_appe"], 0, 0, conf)
        b = {"state": torch.as_tensor(state, device=dev), "hand": torch.as_tensor(hand, device=dev), "qfeat": torch.as_tensor(qfeat, device=dev),
             "face": torch.as_tensor(face, device=dev), "face_mask": torch.as_tensor(fmask, device=dev),
             "appe": torch.as_tensor(appe, device=dev), "appe_mask": torch.as_tensor(amask, device=dev)}
        if "stream" in self.need:
            b["query"] = torch.as_tensor(query, device=dev)
            b["_states"] = stream_state
        return b




# --------------------------------------------------------------------------- tracker plumbing
def build_tracker_classes():
    """ARMemTrack / ARMemTracker (defined lazily: importing phalppp.tracker pulls the whole tracker stack)."""
    from phalppp.phalp.external.deep_sort_.track import _extract_face_from_detection, _is_face_enabled
    from phalppp.tracker import learned_assoc as LA
    from phalppp.tracker.memory_patch import LearnedTracker, MemAppeTrack, _mem_appe

    class ARMemTrack(MemAppeTrack):
        scorer: ARMemScorer = None          # set by the tracker
        cuts: list = None                   # shared list of cut frames (the tracker's)

        def _memory_update_from(self, detection_data, skip_appe=False):
            super()._memory_update_from(detection_data, skip_appe)
            sc = type(self).scorer
            if sc is None or "stream" not in sc.need:
                return
            f_emb, f_q, f_size = (None, 0.0, 0.0)
            if _is_face_enabled(self.cfg):
                f_emb, f_q, f_size = _extract_face_from_detection(detection_data, int(self.cfg.face.embedding_dim))
            ed = detection_data.get("extra_data") if isinstance(detection_data.get("extra_data"), dict) else {}
            t = int(detection_data["time"]); prev = getattr(self, "_armem_last_t", None)
            cuts = type(self).cuts or []
            cut_between = 0.0 if prev is None else float(bisect.bisect_right(cuts, prev) != bisect.bisect_right(cuts, t))
            tok = sc.obs_token(f_emb if f_q > 0 else None, f_q, f_size, float(ed.get("face_frontal", 0.0) or 0.0), _mem_appe(detection_data),
                               0 if prev is None else t - prev, cut_between, float(detection_data.get("conf", 1.0)))
            self.armem_state = sc.step(getattr(self, "armem_state", None), tok)
            self._armem_last_t = t

        def absorb(self, other):
            res = super().absorb(other)
            if getattr(other, "armem_state", None) is not None and (getattr(self, "armem_state", None) is None or other.hits > self.hits):
                self.armem_state = other.armem_state         # the older identity's state carries the long history
            return res

    class ARMemTracker(LearnedTracker):
        def __init__(self, cfg, *args, **kwargs):
            super().__init__(cfg, *args, **kwargs)
            x = cfg.armem
            self.scorer = ARMemScorer(str(x.model), prob=str(x.prob), device="cpu", p_cut=x.p_cut, p_reid=x.p_reid, mode=str(x.mode),
                                      drop=str(getattr(x, "drop", "") or ""), mode_reid=str(getattr(x, "mode_reid", "") or ""),
                                      reid_appe_gate=float(getattr(x, "reid_appe_gate", 0.0) or 0.0),
                                      appe_pca=getattr(x, "appe_pca", None))
            self.p_cut, self.p_reid = self.scorer.thresholds["cut"], self.scorer.thresholds["reid"]
            self._cut_frames = []
            ARMemTrack.scorer = self.scorer; ARMemTrack.cuts = self._cut_frames
            log.info("ARMemTracker: %s (%s) mode=%s prob=%s  acceptance p: cut %.2f  reid %.2f", x.model, self.scorer.type, x.mode, x.prob, self.p_cut, self.p_reid)

        def _initiate_track(self, detection, detection_id):
            if self.tai_iou > 0:                              # keep LearnedTracker's track-aware initialisation veto
                db = np.asarray(detection.detection_data["bbox"], np.float64)
                for t in self.tracks:
                    if t.is_deleted() or t.dormant or not (t.is_confirmed() or t.is_tentative()) or t.time_since_update > self.tai_max_tsu:
                        continue
                    hist = t.track_data.get("history")
                    if hist and LA.xywh_iou(np.asarray(hist[-1]["bbox"], np.float64), db) >= self.tai_iou:
                        self.tai_vetoes += 1
                        return
            new_track = ARMemTrack(self.cfg, self._next_id, self.n_init, self.max_age, detection_data=detection.detection_data,
                                   detection_id=detection_id, dims=[self.A_dim, self.P_dim, self.L_dim])
            new_track.add_predicted()
            self.tracks.append(new_track)
            self._next_id += 1
            self._lb_attach(detection_id)

        def update(self, detections, frame_t, image_name, shot):
            if self._plus and int(shot) == 1:
                self._cut_frames.append(int(frame_t))
            return super().update(detections, frame_t, image_name, shot)

        # ---- deferred identity decisions on the reader's scale (armem.defer_band) --------------------------
        def _lb_split_pairs(self, cost, pairs, confirmed_tracks, detections, detection_indices, ambiguous_cols=()):
            """The base late binding judges 'uncertain' on the hand-set cost scale (1 - face similarity); with the reader the cut
            cost is -log p, so it never fires.  With armem.defer_band > 0 a cut match whose reader probability is accepted but
            below (acceptance threshold + band) is not committed: the detection starts a new track carrying the candidate
            identities (all candidates with a finite cost), and the base late-binding resolution decides later from bank evidence."""
            band = float(getattr(self.cfg.armem, "defer_band", 0.0) or 0.0)
            if band <= 0:
                return super()._lb_split_pairs(cost, pairs, confirmed_tracks, detections, detection_indices, ambiguous_cols)
            if not getattr(self, "lb_on", False):
                return pairs
            kept = []
            for r, c in pairs:
                p = float(np.exp(-float(cost[r, c]))) if np.isfinite(cost[r, c]) else 0.0
                if p >= self.p_cut + band:
                    kept.append((r, c)); continue
                col = cost[:, c]
                rows = [rr for rr in np.argsort(col) if np.isfinite(col[rr]) and col[rr] < 50.0]
                self._lb_pending[int(detection_indices[c])] = [(int(self.tracks[confirmed_tracks[rr]].track_id), float(col[rr])) for rr in rows]
                self.armem_deferred = getattr(self, "armem_deferred", 0) + 1
            return kept

        # ---- young-track absorption by the reader (armem.merge) ------------------------------------------
        def _merge_young_tracks(self, frame_t, matched_idx):
            """Same candidate sets as LearnedTracker (young tracks with a face within merge_max_age frames of their birth; confirmed
            lost / retired identities born and last seen before the young track), but the decision is the reader's: the young
            track's best-face detection is the query, the candidates' banks are read exactly as at a re-id decision (rank-mode
            rule gate included), and the best candidate is absorbed when its probability >= armem.p_merge (default: the re-id
            threshold).  Off unless armem.merge=True."""
            x = self.cfg.armem
            if not bool(getattr(x, "merge", False)):
                return super()._merge_young_tracks(frame_t, matched_idx)
            max_age = int(self.mem.merge_max_age)
            p_th = float(x.p_merge) if getattr(x, "p_merge", None) is not None else float(self.p_reid)
            noface = bool(getattr(x, "merge_noface", False))
            ok = lambda t: t.memory is not None and (t.memory.has_face() or (noface and t.memory.has_appe()))
            young = [t for i, t in enumerate(self.tracks) if i in matched_idx and not t.is_deleted()
                     and (frame_t - t.time_init) <= max_age and ok(t)]
            if not young:
                return []
            olds = [t for i, t in enumerate(self.tracks) if i not in matched_idx and t.is_confirmed() and t.time_since_update >= 1 and ok(t)]
            olds += [t for t in self.retired_tracks if ok(t)]
            if not olds:
                return []
            dim = int(self.cfg.face.embedding_dim); merges = []
            for y in sorted(young, key=lambda t: t.time_init):
                cands = [o for o in olds if not (o.time_init >= y.time_init or o.last_update_t >= y.time_init)]
                if not cands:
                    continue
                hist = y.track_data.get("history") or []
                best_dd, best_q, best_face = None, 0.0, None
                for dd in hist:
                    if int(dd.get("time", -1)) < int(y.time_init):
                        continue
                    f_emb, f_q, f_size = _extract_face_from_detection(dd, dim)
                    if f_q > best_q:
                        best_dd, best_q, best_face = dd, f_q, (f_emb, f_q, f_size)
                if best_dd is None and noface:                         # no usable face: query = newest detection with an appearance
                    for dd in reversed(hist):
                        if int(dd.get("time", -1)) >= int(y.time_init) and _mem_appe(dd) is not None:
                            best_dd, best_face = dd, (None, 0.0, 0.0); break
                if best_dd is None:
                    continue
                f_emb, f_q, f_size = best_face; appe = _mem_appe(best_dd)
                row = []
                for o in cands:
                    f = dict(rule=0.0, _track=o, _det=best_dd, _face=f_emb, _face_q=float(f_q), _face_size=float(f_size), _appe=appe,
                             _t=int(frame_t), _is_cut=False, _cuts=self._cut_frames)
                    row.append([f])
                p = self.scorer.prob_matrix("mem", row)[:, 0]
                k = int(np.argmax(p)); best, best_s = cands[k], float(p[k])
                if best_s < p_th:
                    continue
                since_t = int(y.time_init)
                young_id, old_id = y.absorb(best)
                olds.remove(best)
                if best.retired:
                    self.retired_tracks.remove(best)
                self.metric.rename_target(young_id, old_id)
                if self.oracle is not None:
                    self.oracle.rename(young_id, old_id)
                self.id_merges.append((int(young_id), int(old_id), since_t))
                merges.append({"young_id": int(young_id), "old_id": int(old_id), "since": since_t, "sim": best_s, "old_was_retired": bool(best.retired)})
            self.armem_merges = getattr(self, "armem_merges", 0) + len(merges)
            return merges

        def _mem_feats_matrix(self, cands, detections, det_indices, is_cut):
            appe, face, face_q, face_size = self._det_identity_features(detections, det_indices)
            feats = []
            for t in cands:
                row = []
                for c, di in enumerate(det_indices):
                    dd = detections[di].detection_data
                    f = LA.mem_features(t, dd, self._frame_t, is_cut, self._setup_prior if is_cut else None, len(det_indices), len(cands),
                                        face[c], float(face_q[c]), float(face_size[c]), _mem_appe(dd))
                    f.update(_track=t, _det=dd, _face=face[c], _face_q=float(face_q[c]), _face_size=float(face_size[c]), _appe=appe[c],
                             _t=int(self._frame_t), _is_cut=bool(is_cut), _cuts=self._cut_frames)
                    row.append(f)
                feats.append(row)
            return feats

    return ARMemTrack, ARMemTracker
