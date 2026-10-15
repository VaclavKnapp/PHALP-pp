#!/usr/bin/env python
"""MovieNet person / character labels on Titanic (tt0120338) -> PHALP tracking clips + GT (benchmark-only, out-of-distribution film).
CPU only.  Steps, in order:

    python -m eval.prepare.movienet decode      # DVD titles -> master videos + 64x28 / 160x70 thumbnails (ffmpeg)
    python -m eval.prepare.movienet match       # global NCC match of every keyframe to the master
    python -m eval.prepare.movienet cuts        # master shot cuts
    python -m eval.prepare.movienet local       # local NCC curves around the global matches
    python -m eval.prepare.movienet spatial     # MovieNet <-> master pixel map
    python -m eval.prepare.movienet place       # exact keyframe placement
    python -m eval.prepare.movienet offsets     # cross-check of the temporal map
    python -m eval.prepare.movienet gt          # aligned keyframe GT table (+ audited label fixes)
    python -m eval.prepare.movienet spot        # overlays on the master for visual QA (optional)
    python -m eval.prepare.movienet build       # clips (mp4 + GT pkl + json) of 20/10/5/2/1 min + the full span, manifest
    python -m eval.prepare.movienet titanic80   # the 3 x 30-min windows and the 80-clip paper subset (bench_titanic80)
    python -m eval.prepare.movienet check       # read-back check of the built clips

Inputs under $PHALPPP_DATA/movienet: ``annotation/tt0120338.json`` and ``meta/tt0120338.json`` (MovieNet, OpenDataLab/MovieNet on
OpenXLab: annotation.v1 + meta.v1), ``keyframes/tt0120338/*.jpg`` (the film's 8,670 240p keyframes from movie1K.keyframes.240p.v1.zip,
member 240P/tt0120338.tar) and ``dvd/disc1.mkv``, ``dvd/disc2.mkv`` (the main titles of the two NTSC DVDs of the film, soft-telecined
23.976 fps, letterboxed 718x368 at y=54).  Outputs: ``movienet/work/titanic/`` (decodes, matches, alignment; deletable after the build)
and ``movienet/clips/titanic/<clip>/<clip>.{mp4,pkl,json}`` + manifest.json; QA overlays under $PHALPPP_WORK/prepare_qa/movienet.

Alignment: master = disc 1 frames then disc 2 frames (global index 0..280,317), native decode (soft telecine -> 23.976 progressive),
crop 718x368+0+54, square-pixel scale 850x368.  MovieNet labels sit on keyframes (shot_idx, img_idx) without frame indices; every
keyframe is placed on the master by NCC (match, local, place); MovieNet frame -> master frame is piecewise constant (+47 ... +78,
offsets: cross-check only).  Spatial: MovieNet 1653x720 X = sx*u + tx, Y = sy*v + ty (u, v master pixels; ECC on 400 keyframes).

GT (one pkl per clip, only the labelled keyframes): gt_bbox / gt_track_id = MovieNet 'detected' body boxes with a cast pid -> stable
integer id per film (cast order of the MovieNet meta, 1-based); one box per (frame, id) (larger kept, smaller -> ignore).  Full-body
(visible extent) boxes -> scored with IoU.  extra_data['ignore_regions'] = pid 'others' boxes, unidentified 'annotated' boxes (amodal,
clipped to the frame), boxes with ambiguous possible_pids -- minus any that overlap an identity box with IoU >= 0.4.  Keyframes whose
placement is unreliable (NCC < MIN_NCC or not monotone) are dropped.  Boxes found wrong by a visual audit (titanic_label_fixes.json,
next to this file) are moved to the ignore regions.
"""
import glob, json, os, pickle, subprocess, sys
from collections import Counter, defaultdict

import cv2
import numpy as np

from phalppp.paths import work_dir
from eval.datasets import D, clips_of

FILM = "titanic"; IMDB = "tt0120338"
ANN = D("movienet", "annotation", f"{IMDB}.json"); META = D("movienet", "meta", f"{IMDB}.json"); KF = D("movienet", "keyframes", IMDB)
DVDS = [D("movienet", "dvd", "disc1.mkv"), D("movienet", "dvd", "disc2.mkv")]
WORK = D("movienet", "work", FILM); OUT = D("movienet", "clips"); FDIR = f"{OUT}/{FILM}"
MASTERS = [f"{FDIR}/_master/disc1.mp4", f"{FDIR}/_master/disc2.mp4"]
LABEL_FIXES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "titanic_label_fixes.json")
RES = work_dir("prepare_qa", "movienet"); SPOT = f"{RES}/spot"
FPS = 24000 / 1001; W, H = 850, 368
ONE = 1439; LENGTHS = ((20 * ONE + 10, "20"), (10 * ONE - 5, "10"), (5 * ONE - 3, "05"), (2 * ONE, "02"), (ONE, "01"))   # 28790/14385/7192/2878/1439
MIN_NCC = 0.85
PAL = [(230, 25, 75), (60, 180, 75), (255, 225, 25), (0, 130, 200), (245, 130, 48), (145, 30, 180), (70, 240, 240), (240, 50, 230),
       (210, 245, 60), (250, 190, 212), (0, 128, 128), (220, 190, 255), (170, 110, 40), (255, 250, 200), (128, 0, 0), (170, 255, 195)]


# ------------------------------------------------------------------------------------------------ decoding
def decode():
    """Masters (crop 718x368+0+54, scale 850x368, one output frame per decoded progressive frame at 23.976) and the analysis
    thumbnails derived from them (64x28 rgb24 and 160x70 gray raw frames).  The build asserts 280,318 master frames in total
    (disc 1 155,357 + disc 2 124,961)."""
    os.makedirs(f"{FDIR}/_master", exist_ok=True); os.makedirs(WORK, exist_ok=True)
    for d, (src, mp4) in enumerate(zip(DVDS, MASTERS), 1):
        if not os.path.isfile(mp4):
            subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", src, "-map", "0:v:0", "-fps_mode", "passthrough",
                            "-vf", "crop=718:368:0:54,scale=850:368,setsar=1,setpts=N/(24000/1001)/TB", "-r", "24000/1001",
                            "-an", "-c:v", "libx264", "-crf", "16", mp4], check=True)
        for size, fmt, ext in (("64:28", "rgb24", "64x28.rgb"), ("160:70", "gray", "160x70.gray")):
            out = f"{WORK}/dvd{d}_{ext}"
            if not os.path.isfile(out):
                subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", mp4, "-vf", f"scale={size}:flags=area",
                                "-f", "rawvideo", "-pix_fmt", fmt, out], check=True)
        print(f"disc {d}: {int(cv2.VideoCapture(mp4).get(cv2.CAP_PROP_FRAME_COUNT))} master frames", flush=True)


# ------------------------------------------------------------------------------------------------ alignment
def match():
    """Global NCC match of every MovieNet keyframe to the master thumbnails (disc 1 frames then disc 2 frames)."""
    W = WORK
    def load(d):
        a = np.memmap(f'{W}/dvd{d}_64x28.rgb', np.uint8, 'r').reshape(-1, 28, 64, 3); return a
    D = [load(1), load(2)]; n1 = len(D[0]); N = n1 + len(D[1]); print('master frames', n1, len(D[1]), N, flush=True)
    def norm(x):
        x = x.astype(np.float32); x -= x.mean(1, keepdims=True); x /= np.linalg.norm(x, axis=1, keepdims=True) + 1e-6; return x
    gray = lambda a: (a[..., 0] * .299 + a[..., 1] * .587 + a[..., 2] * .114).reshape(len(a), -1)
    kfs = sorted(glob.glob(f'{KF}/*.jpg'))
    K = np.stack([cv2.cvtColor(cv2.resize(cv2.imread(f), (64, 28), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB) for f in kfs])
    Kn = norm(gray(K.astype(np.float32)))
    best = np.full((len(kfs), 3), -2, np.float32); bidx = np.zeros((len(kfs), 3), np.int64)
    CH = 20000
    for s in range(0, N, CH):
        idx = np.arange(s, min(N, s + CH))
        blk = np.concatenate([D[0][idx[idx < n1]], D[1][idx[idx >= n1] - n1]]) if True else None
        M = norm(gray(blk.astype(np.float32)))
        S = Kn @ M.T                                                    # (nk, CH)
        top = np.argpartition(-S, 3, axis=1)[:, :3]
        for j in range(3):
            v = S[np.arange(len(kfs)), top[:, j]]
            allv = np.concatenate([best, v[:, None]], 1); alli = np.concatenate([bidx, (top[:, j] + s)[:, None]], 1)
            o = np.argsort(-allv, 1)[:, :3]; best = np.take_along_axis(allv, o, 1); bidx = np.take_along_axis(alli, o, 1)
        print(s, flush=True)
    names = [os.path.basename(f)[:-4] for f in kfs]
    json.dump({'names': names, 'best': best.tolist(), 'idx': bidx.tolist(), 'n1': n1, 'N': N}, open(f'{W}/kf_global_match.json', 'w'))


def cuts():
    """Cut detector on the 64x28 RGB thumbnails (colour-histogram chi2 + pixel difference, adaptive): cuts.json = first frame of each new shot."""
    W = WORK
    D = [np.memmap(f'{W}/dvd{d}_64x28.rgb', np.uint8, 'r').reshape(-1, 28, 64, 3) for d in (1, 2)]
    n1 = len(D[0]); out = []; score_all = []
    for d, a in enumerate(D):
        pix = np.zeros(len(a), np.float32); hist = np.zeros(len(a), np.float32); prev = None; ph = None
        for s in range(0, len(a), 20000):
            b = np.asarray(a[s:s + 20000]).astype(np.int16)
            q = (b // 32).reshape(len(b), -1, 3); code = q[..., 0] * 64 + q[..., 1] * 8 + q[..., 2]
            h = np.stack([np.bincount(c, minlength=512) for c in code]).astype(np.float32) / code.shape[1]
            allb = b if prev is None else np.concatenate([prev[None], b]); allh = h if ph is None else np.concatenate([ph[None], h])
            dp = np.abs(np.diff(allb, axis=0)).mean((1, 2, 3)); dh = 0.5 * np.abs(np.diff(allh, axis=0)).sum(1)
            off = 1 if prev is None else 0
            pix[s + off:s + len(b)] = dp; hist[s + off:s + len(b)] = dh; prev = b[-1]; ph = h[-1]
        sc = hist * 1.0 + pix / 64.0
        for i in range(1, len(a)):
            lo, hi = max(1, i - 12), min(len(a), i + 13)
            nb = np.concatenate([sc[lo:i], sc[i + 1:hi]])
            if sc[i] > 0.25 and sc[i] > 3 * np.median(nb) + 0.05 and sc[i] >= nb.max():
                out.append(int(i + d * n1))
        score_all.append(sc)
    np.save(f'{W}/cut_score.npy', np.concatenate(score_all))
    json.dump({'cuts': out, 'n1': n1}, open(f'{W}/cuts.json', 'w')); print('cuts', len(out))


def local():
    """Per-keyframe NCC curve in +-20 frames around its global best (decisive = best beats every frame >= 3 away by a margin)."""
    import collections as C
    W = WORK
    d1 = np.memmap(f'{W}/dvd1_64x28.rgb', np.uint8, 'r').reshape(-1, 28, 64, 3); d2 = np.memmap(f'{W}/dvd2_64x28.rgb', np.uint8, 'r').reshape(-1, 28, 64, 3)
    n1 = len(d1); N = n1 + len(d2)
    def fr(a, b):
        a, b = max(0, a), min(N, b); idx = np.arange(a, b)
        return a, np.concatenate([d1[idx[idx < n1]], d2[idx[idx >= n1] - n1]]).astype(np.float32)
    def g(x): x = (x[..., 0] * .299 + x[..., 1] * .587 + x[..., 2] * .114).reshape(len(x), -1); x = x - x.mean(1, keepdims=True); return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-6)
    import cv2
    m = json.load(open(f'{W}/kf_global_match.json')); cuts = np.array(json.load(open(f'{W}/cuts.json'))['cuts'])
    res = {}
    for n, i0, b0 in zip(m['names'], m['idx'], m['best']):
        k = cv2.cvtColor(cv2.resize(cv2.imread(f'{KF}/{n}.jpg'), (64, 28), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)[None].astype(np.float32)
        a, F = fr(i0[0] - 20, i0[0] + 21); s = (g(F) @ g(k)[0])
        j = int(np.argmax(s)); far = np.concatenate([s[:max(0, j - 2)], s[j + 3:]])
        marg = float(s[j] - far.max()) if len(far) else 1.0
        y = a + j; cp = cuts[cuts <= y]; cn = cuts[cuts > y]
        res[n] = dict(y=int(y), score=float(s[j]), margin=marg, cprev=int(cp[-1]) if len(cp) else 0, cnext=int(cn[0]) if len(cn) else N)
    json.dump(res, open(f'{W}/kf_local.json', 'w'))
    dec = {n: r for n, r in res.items() if r['score'] > 0.9 and r['margin'] > 0.01}
    print('decisive', len(dec), 'of', len(res))
    for im in range(3):
        v = [r['y'] - r['cprev'] for n, r in dec.items() if n.endswith(f'img_{im}')]; e = [r['cnext'] - r['y'] for n, r in dec.items() if n.endswith(f'img_{im}')]
        print('img', im, 'y-cprev', C.Counter(v).most_common(6), ' cnext-y', C.Counter(e).most_common(6))


def spatial():
    """ECC affine registration of 400 decisive keyframes: MovieNet (1653x720) <-> master (850x368) pixel map -> spatial.json."""
    W = WORK
    d1 = np.memmap(f'{W}/dvd1_160x70.gray', np.uint8, 'r').reshape(-1, 70, 160); d2 = np.memmap(f'{W}/dvd2_160x70.gray', np.uint8, 'r').reshape(-1, 70, 160); n1 = len(d1)
    fr = lambda i: d1[i] if i < n1 else d2[i - n1]
    r = json.load(open(f'{W}/kf_local.json'))
    dec = sorted([(v['margin'], n, v) for n, v in r.items() if v['score'] > 0.95 and v['margin'] > 0.03], reverse=True)[:400]
    P = []
    for _, n, v in dec:
        k = cv2.cvtColor(cv2.imread(f'{KF}/{n}.jpg'), cv2.COLOR_BGR2GRAY).astype(np.float32)   # 551x240
        best = None
        for dy in (-1, 0, 1):                                              # neighbouring frames too (keyframe index noise)
            t = fr(v['y'] + dy).astype(np.float32)
            # warp maps template (DVD 160x70) coords -> keyframe coords (551x240): kf = M @ [u, v, 1]
            M = np.array([[551 / 160, 0, 0], [0, 240 / 70, 0]], np.float32)
            try:
                cc, M = cv2.findTransformECC(t, k, M, cv2.MOTION_AFFINE, (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-6), None, 5)
            except cv2.error:
                continue
            if best is None or cc > best[0]: best = (cc, M)
        if best and best[0] > 0.9: P.append(np.r_[best[1].ravel(), v["y"]])
    P = np.array(P); Y = P[:, 6]; P = P[:, :6]
    for nm, s in (("disc1", Y < n1), ("disc2", Y >= n1)): print(nm, s.sum(), np.median(P[s], 0).round(3))
    print('registered', len(P))
    med = np.median(P, 0); print('median kf<-dvd160 affine', med.round(4), 'iqr', (np.quantile(P, .75, 0) - np.quantile(P, .25, 0)).round(4))
    # invert to MovieNet(1653x720) -> master(850x368): X = 3*kf ; master u = dvd160 u * 850/160
    a, b, c, d, e, f = med
    # kf_x = a u + b v + c ; kf_y = d u + e v + f  (u,v in 160x70). Ignore shear (b,d), report
    sx = 3 * a * 160 / 850; sy = 3 * e * 70 / 368          # MovieNet px per master px
    tx = 3 * c; ty = 3 * f
    print(f'MovieNet X = {sx:.5f} * u_master + {tx:.2f};  Y = {sy:.5f} * v_master + {ty:.2f}   (shear {b:.4f} {d:.4f})')
    json.dump(dict(sx=sx, sy=sy, tx=tx, ty=ty, n=len(P), raw_median=med.tolist(), iqr=(np.quantile(P, .75, 0) - np.quantile(P, .25, 0)).tolist()), open(f'{W}/spatial.json', 'w'))


def place():
    """Exact placement of each keyframe on the master: monotone backbone (LIS of reliable matches), then a local NCC search."""
    import collections as C
    W = WORK
    d1 = np.memmap(f'{W}/dvd1_160x70.gray', np.uint8, 'r').reshape(-1, 70, 160); d2 = np.memmap(f'{W}/dvd2_160x70.gray', np.uint8, 'r').reshape(-1, 70, 160); n1 = len(d1); N = n1 + len(d2)
    def frames(a, b):
        a, b = max(0, a), min(N, b); idx = np.arange(a, b)
        return a, np.concatenate([d1[idx[idx < n1]], d2[idx[idx >= n1] - n1]]).astype(np.float32)
    def nz(x):
        x = x.reshape(len(x), -1)[:, MASK]; x = x - x.mean(1, keepdims=True); return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-6)
    sp = json.load(open(f'{W}/spatial.json')); M = np.array(sp['raw_median'], np.float32).reshape(2, 3)
    # valid region of the DVD160 frame that the keyframe covers (all of it here) minus a 2px border
    MASK = np.zeros((70, 160), bool); MASK[2:-2, 2:-2] = True; MASK = MASK.ravel()
    cuts = np.array(json.load(open(f'{W}/cuts.json'))['cuts'])
    loc = json.load(open(f'{W}/kf_local.json'))
    names = sorted(loc, key=lambda n: (int(n.split('_')[1]), int(n.split('_')[3])))
    def kf_warp(n):
        k = cv2.cvtColor(cv2.imread(f'{KF}/{n}.jpg'), cv2.COLOR_BGR2GRAY).astype(np.float32)
        return cv2.warpAffine(k, M, (160, 70), flags=cv2.INTER_AREA | cv2.WARP_INVERSE_MAP)[None]
    # 1) monotone backbone: longest increasing subsequence over reliable matches
    rel = [i for i, n in enumerate(names) if loc[n]['score'] > 0.9]
    ys = [loc[names[i]]['y'] for i in rel]
    import bisect
    tails, tidx, prev = [], [], [-1] * len(ys)
    for j, y in enumerate(ys):
        p = bisect.bisect_left(tails, y)
        if p == len(tails): tails.append(y); tidx.append(j)
        else: tails[p] = y; tidx[p] = j
        prev[j] = tidx[p - 1] if p else -1
    seq = []; j = tidx[-1]
    while j >= 0: seq.append(rel[j]); j = prev[j]
    back = set(seq); print('reliable', len(rel), 'backbone', len(back))
    by = {i: loc[names[i]]['y'] for i in back}
    out = {}
    # neighbours in backbone
    bl = sorted(back)
    import bisect as B
    for i, n in enumerate(names):
        p = B.bisect_left(bl, i)
        lo = by[bl[p - 1]] if p > 0 and bl[p - 1] < i else (by[bl[p - 1]] if p > 0 else 0)
        if p < len(bl) and bl[p] == i:
            hi_i = p + 1; lo = by[bl[p - 1]] if p > 0 else 0
        else:
            hi_i = p
        hi = by[bl[hi_i]] if hi_i < len(bl) else N - 1
        if hi - lo > 6000:                                               # runaway window (should not happen): centre on global match
            g = loc[n]['y']; lo, hi = max(lo, g - 3000), min(hi, g + 3000)
        a, F = frames(lo, hi + 1); s = nz(F) @ nz(kf_warp(n))[0]
        j = int(np.argmax(s)); y = a + j
        far = np.concatenate([s[:max(0, j - 2)], s[j + 3:]]); marg = float(s[j] - far.max()) if len(far) else 1.0
        # tie set: contiguous frames around j within 0.003 of best (static shot)
        l = j
        while l - 1 >= 0 and s[l - 1] >= s[j] - 0.006: l -= 1
        r = j
        while r + 1 < len(s) and s[r + 1] >= s[j] - 0.006: r += 1
        cp = cuts[cuts <= y]; cn = cuts[cuts > y]; c0 = int(cp[-1]) if len(cp) else 0; c1 = int(cn[0]) if len(cn) else N
        k = int(n.split('_')[3]) + 1; pred = c0 + k * (c1 - c0 - 1) // 4
        yy = int(np.clip(pred, a + l, a + r)) if r > l else y
        # second-best peak in a different DVD shot (identical shot repeated?)
        other = [(float(s[t]), int(a + t)) for t in np.argsort(-s)[:50] if not (c0 <= a + t < c1)]
        out[n] = dict(y=int(yy), y_ncc=int(y), score=float(s[j]), margin=marg, tie=[int(a + l), int(a + r)], shot_dvd=[c0, c1], pred=int(pred), lo=int(lo), hi=int(hi),
                      other_shot_best=other[0] if other else None, backbone=i in back)
    json.dump(out, open(f'{W}/kf_placement.json', 'w'), indent=0)
    sc = np.array([v['score'] for v in out.values()]); print('score quantiles', np.quantile(sc, [0, .01, .05, .5]).round(3))
    amb = [n for n, v in out.items() if v['other_shot_best'] and v['other_shot_best'][0] > v['score'] - 0.02]
    print('ambiguous vs other shot', len(amb)); print('tie width', C.Counter(min(20, v['tie'][1] - v['tie'][0]) for v in out.values()).most_common(8))
    mono = [out[n]['y'] for n in names]; print('non-monotone steps', sum(1 for a, b in zip(mono, mono[1:]) if b < a))


def offsets():
    """Cross-check: piecewise MovieNet-frame -> master-frame offsets from the scene frame ranges vs. the master cuts."""
    import collections as C
    W = WORK
    P = json.load(open(f'{W}/kf_placement.json')); A = json.load(open(ANN))
    rows = []
    for sc in A['scene']:
        s, x = sc['shot'][0], sc['frame'][0]
        v = P.get(f'shot_{s:04d}_img_0')
        if v is None or v['score'] < 0.9: continue
        c0, c1 = v['shot_dvd']
        rows.append((x, c0 - x, v['y'] - c0, c1 - c0, round(v['score'], 3)))
    segs = []
    for x, off, *_ in rows:
        if segs and segs[-1][2] == off: segs[-1][1] = x; segs[-1][3] += 1
        else: segs.append([x, x, off, 1])
    print('scene starts used', len(rows))
    for s in segs: print('MovieNet frames %6d..%6d  offset %+d  (n=%d)' % tuple(s))
    json.dump({'scene_points': rows, 'segments': segs}, open(f'{W}/offsets.json', 'w'))


# ------------------------------------------------------------------------------------------------ GT + clips
def iou(a, b):
    ax0, ay0, aw, ah = a; bx0, by0, bw, bh = b
    iw = max(0.0, min(ax0 + aw, bx0 + bw) - max(ax0, bx0)); ih = max(0.0, min(ay0 + ah, by0 + bh) - max(ay0, by0))
    i = iw * ih; return i / max(1e-6, aw * ah + bw * bh - i)


def load():
    A = json.load(open(ANN)); meta = json.load(open(META)); sp = json.load(open(f"{WORK}/spatial.json"))
    P = json.load(open(f"{WORK}/kf_placement.json")); cuts = json.load(open(f"{WORK}/cuts.json"))
    return A, meta, sp, P, cuts


def to_master(bb, sp):
    """MovieNet [x0, y0, x1, y1] (1653x720) -> master xywh clipped to the 850x368 frame; None if < 25 % survives."""
    x0, y0, x1, y1 = bb
    u0, u1 = (x0 - sp["tx"]) / sp["sx"], (x1 - sp["tx"]) / sp["sx"]; v0, v1 = (y0 - sp["ty"]) / sp["sy"], (y1 - sp["ty"]) / sp["sy"]
    full = max(1e-6, (u1 - u0) * (v1 - v0))
    cu0, cu1, cv0, cv1 = max(0, u0), min(W, u1), max(0, v0), min(H, v1)
    if cu1 - cu0 < 4 or cv1 - cv0 < 4 or (cu1 - cu0) * (cv1 - cv0) < 0.25 * full:
        return None
    return [float(cu0), float(cv0), float(cu1 - cu0), float(cv1 - cv0)]


def gt_table():
    """-> {master_frame: frame-dict}, id map, dropped list, stats.  Written to WORK/titanic_gt_frames.pkl."""
    A, meta, sp, P, cuts = load()
    cast_order = [c["id"] for c in meta["cast"]]
    pids = sorted({c["pid"] for c in A["cast"] if c["pid"] not in (None, "others")}, key=lambda p: cast_order.index(p) if p in cast_order else 10 ** 6)
    idmap = {p: i + 1 for i, p in enumerate(pids)}; names = {c["id"]: c["character"] for c in meta["cast"]}
    by_kf = defaultdict(list)
    for c in A["cast"]:
        by_kf[f"shot_{c['shot_idx']:04d}_img_{c['img_idx']}"].append(c)
    order = sorted(P, key=lambda n: (int(n.split("_")[1]), int(n.split("_")[3])))
    ys = [P[n]["y"] for n in order]; pos = {n: i for i, n in enumerate(order)}
    dropped, frames, used = [], {}, {}
    st = Counter()
    for n, boxes in sorted(by_kf.items()):
        v = P[n]; i = pos[n]
        mono = (i == 0 or ys[i - 1] <= v["y"]) and (i == len(ys) - 1 or v["y"] <= ys[i + 1])
        has_id = any(b["pid"] not in (None, "others") for b in boxes)
        st["kf_labelled"] += 1; st["kf_with_identity"] += has_id
        if v["score"] < MIN_NCC or not mono:
            dropped.append(dict(kf=n, y=v["y"], ncc=round(v["score"], 3), monotone=mono, identity_boxes=sum(b["pid"] not in (None, "others") for b in boxes)))
            st["kf_dropped"] += 1; st["kf_dropped_with_identity"] += has_id; continue
        if not has_id:
            continue
        idb, ign = {}, []
        for b in sorted(boxes, key=lambda b: -(b["body"]["bbox"][2] - b["body"]["bbox"][0]) * (b["body"]["bbox"][3] - b["body"]["bbox"][1])):
            m = to_master(b["body"]["bbox"], sp)
            if m is None:
                st["box_out_of_frame"] += 1; continue
            amb = b["possible_pids"] is not None and len(b["possible_pids"]) > 1
            if b["pid"] not in (None, "others") and not amb and b["body"]["type"] == "detected":
                tid = idmap[b["pid"]]
                if tid in idb:
                    ign.append(m); st["dup_id_to_ignore"] += 1
                else:
                    idb[tid] = (m, b["id"])
            else:
                ign.append(m); st["ambiguous_to_ignore" if amb else ("others_to_ignore" if b["pid"] == "others" else "annotated_to_ignore")] += 1
        if not idb:
            continue
        keep_ign = [g for g in ign if all(iou(g, m) < 0.4 for m, _ in idb.values())]
        st["ignore_dropped_overlap"] += len(ign) - len(keep_ign)
        y = v["y"]
        if y in frames:                                          # two keyframes on one master frame: keep the better match
            if used[y]["score"] >= v["score"]:
                st["kf_same_frame"] += 1; continue
        ids = sorted(idb)
        frames[y] = {"gt_bbox": np.asarray([idb[t][0] for t in ids], np.float32).reshape(-1, 4),
                     "extra_data": {"gt_track_id": ids, "gt_class": [], "orig_track_id": [idb[t][1] for t in ids], "ignore_regions": keep_ign,
                                    "source_keyframe": n, "source_master_frame": int(y), "align_ncc": round(v["score"], 4),
                                    "dvd_shot": v["shot_dvd"]}}
        used[y] = v
    fx = json.load(open(LABEL_FIXES))["fixes"]
    for f in fx:                                               # audited MovieNet label errors -> ignore regions
        fr = frames.get(f["master_frame"]); ids = fr["extra_data"]["gt_track_id"] if fr else []
        assert f["track_id"] in ids, f
        j = ids.index(f["track_id"]); fr["extra_data"]["ignore_regions"].append(fr["gt_bbox"][j].tolist())
        keep = [k for k in range(len(ids)) if k != j]
        fr["gt_bbox"] = fr["gt_bbox"][keep].reshape(-1, 4); fr["extra_data"]["gt_track_id"] = [ids[k] for k in keep]
        fr["extra_data"]["orig_track_id"] = [fr["extra_data"]["orig_track_id"][k] for k in keep]; st["audit_fixed_to_ignore"] += 1
        if not keep:
            del frames[f["master_frame"]]; st["audit_frames_emptied"] += 1
    st["gt_frames"] = len(frames); st["gt_boxes"] = int(sum(len(f["gt_bbox"]) for f in frames.values()))
    st["ignore_boxes"] = int(sum(len(f["extra_data"]["ignore_regions"]) for f in frames.values()))
    st["identities"] = len({t for f in frames.values() for t in f["extra_data"]["gt_track_id"]})
    idinfo = {idmap[p]: dict(pid=p, character=names.get(p, p), boxes=sum(1 for f in frames.values() for t in f["extra_data"]["gt_track_id"] if t == idmap[p])) for p in pids}
    pickle.dump(dict(frames=frames, idinfo=idinfo, stats=dict(st), dropped=dropped), open(f"{WORK}/titanic_gt_frames.pkl", "wb"))
    json.dump(dropped, open(f"{RES}/titanic_dropped_keyframes.json", "w"), indent=1)
    print(json.dumps(dict(st), indent=1)); print("identities:", json.dumps(idinfo))
    return frames, idinfo


class Master:
    """Sequential / random frame access over the two disc masters with one global index."""
    def __init__(self):
        import cv2
        self.cv2 = cv2; self.n = [int(cv2.VideoCapture(m).get(cv2.CAP_PROP_FRAME_COUNT)) for m in MASTERS]; self.cap = None; self.d = None; self.pos = None

    def read(self, g):
        cv2 = self.cv2; d = 0 if g < self.n[0] else 1; i = g - (0 if d == 0 else self.n[0])
        if self.d != d or self.pos is None or i < self.pos or i - self.pos > 300:
            self.cap = cv2.VideoCapture(MASTERS[d]); self.d = d; self.cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, i - 48)); self.pos = int(self.cap.get(cv2.CAP_PROP_POS_FRAMES))
        img = None
        while self.pos <= i:
            ok, img = self.cap.read(); self.pos += 1
            if not ok:
                return None
        return img


def draw(img, fr, idinfo, label):
    import cv2
    for g in fr["extra_data"].get("ignore_regions", []):
        x, y, w, h = [int(v) for v in g]; cv2.rectangle(img, (x, y), (x + w, y + h), (128, 128, 128), 1)
    for bb, t in zip(fr["gt_bbox"], fr["extra_data"]["gt_track_id"]):
        x, y, w, h = [int(v) for v in bb]; col = PAL[int(t) % len(PAL)]
        cv2.rectangle(img, (x, y), (x + w, y + h), col, 2)
        cv2.putText(img, f"{t}:{idinfo[t]['character'][:14]}", (x + 3, max(14, y + 16)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2)
    cv2.putText(img, label, (6, H - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
    return img


def spot(extra=None):
    """Overlays on the MASTER (before building clips): >= 12 labelled frames over the film + pairs across shot cuts, each next to the
    MovieNet keyframe (resized to the master geometry) so the frame match and the box placement can be judged together."""
    import cv2
    d = pickle.load(open(f"{WORK}/titanic_gt_frames.pkl", "rb")); frames, idinfo = d["frames"], d["idinfo"]
    sp = json.load(open(f"{WORK}/spatial.json")); os.makedirs(SPOT, exist_ok=True); M = Master()
    ks = sorted(frames); N = len(ks)
    pick = [ks[int(q * (N - 1))] for q in np.linspace(0, 1, 14)]                         # beginning .. end
    # frames right before / after a cut: consecutive labelled keyframes in adjacent DVD shots
    pairs = [(a, b) for a, b in zip(ks, ks[1:]) if frames[a]["extra_data"]["dvd_shot"][1] == frames[b]["extra_data"]["dvd_shot"][0]]
    for a, b in [pairs[int(q * (len(pairs) - 1))] for q in (0.05, 0.3, 0.55, 0.8, 0.97)]:
        pick += [a, b]
    pick += list(extra or [])
    Aff = np.array([[sp["sx"], 0, sp["tx"]], [0, sp["sy"], sp["ty"]]], np.float32) / 3.0   # master -> 240p keyframe coords
    out = []
    for k, g in enumerate(pick):
        fr = frames[g]; img = M.read(g)
        kf = cv2.imread(f"{KF}/{fr['extra_data']['source_keyframe']}.jpg")
        kfw = cv2.warpAffine(kf, Aff, (W, H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        lab = f"master {g} ({g / FPS / 60:.1f} min) {fr['extra_data']['source_keyframe']} ncc {fr['extra_data']['align_ncc']}"
        tile = np.concatenate([draw(img.copy(), fr, idinfo, lab), draw(kfw, fr, idinfo, "MovieNet keyframe (same boxes)")], 1)
        fn = f"{SPOT}/titanic_spot_{k:02d}_m{g:06d}.jpg"; cv2.imwrite(fn, tile, [cv2.IMWRITE_JPEG_QUALITY, 88]); out.append(fn)
    print("\n".join(out))


def cut_list():
    c = json.load(open(f"{WORK}/cuts.json"))["cuts"]; return np.array(sorted(set(c)))


def plan(frames):
    """Benchmark-only (OOD) film: windows of 20/10/5/2/1 min tiled over the labelled span + one full-span clip; all window
    boundaries snapped to the nearest DVD cut, so windows of one length never share a shot."""
    cuts = cut_list(); ks = sorted(frames)
    b0 = int(cuts[cuts <= ks[0]].max()); b1 = int(cuts[cuts > ks[-1]].min()) - 1          # shot containing first / last label
    def snap(f, L):                                                   # nearest cut within L/4, else cut mid-shot (as Hannah does)
        c = int(cuts[np.argmin(np.abs(cuts - f))]); return c if abs(c - f) <= L // 4 else int(f)
    clips = [dict(name=f"{FILM}_benchfull", side="bench_ood", start=b0, end=b1)]
    for L, tag in LENGTHS:
        bounds = [b0]
        while True:
            nxt = snap(bounds[-1] + L, L)
            if nxt > b1 or b1 + 1 - nxt < L // 2:                                     # last window absorbs a short tail
                bounds.append(b1 + 1); break
            bounds.append(nxt)
        k = 0
        for s, e in zip(bounds, bounds[1:]):
            if not any(s <= g < e for g in ks):                         # nothing to score -> no clip
                continue
            clips.append(dict(name=f"{FILM}_bench{tag}_{k:03d}" if tag == "01" else f"{FILM}_bench{tag}_{k:02d}", side="bench_ood", start=s, end=e - 1)); k += 1
    return clips, cuts


def build():
    import cv2
    d = pickle.load(open(f"{WORK}/titanic_gt_frames.pkl", "rb")); frames, idinfo = d["frames"], d["idinfo"]
    clips, cuts = plan(frames); M = Master(); assert sum(M.n) == 280318, M.n
    first = min(c["start"] for c in clips); last = max(c["end"] for c in clips)
    by_start = defaultdict(list)
    for c in clips:
        by_start[c["start"]].append(c); os.makedirs(f"{FDIR}/{c['name']}", exist_ok=True)
    writers = {}
    for g in range(first, last + 1):                      # one sequential pass writes every clip
        img = M.read(g)
        assert img is not None and img.shape[:2] == (H, W), g
        for c in by_start.get(g, []):
            mp4 = f"{FDIR}/{c['name']}/{c['name']}.mp4"
            have = int(cv2.VideoCapture(mp4).get(cv2.CAP_PROP_FRAME_COUNT)) if os.path.exists(mp4) else -1
            writers[c["name"]] = (None if have == c["end"] - c["start"] + 1 else cv2.VideoWriter(mp4 + ".tmp.mp4", cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H)), c)
        for name, (w, c) in list(writers.items()):
            if w is not None:
                w.write(img)
            if g == c["end"]:
                if w is not None:
                    w.release(); os.replace(f"{FDIR}/{name}/{name}.mp4.tmp.mp4", f"{FDIR}/{name}/{name}.mp4")
                del writers[name]
        if g % 20000 == 0:
            print("frame", g, "open writers", len(writers), flush=True)
    man = []
    for c in clips:
        dd = f"{FDIR}/{c['name']}"
        gt = {}
        for g in sorted(f for f in frames if c["start"] <= f <= c["end"]):
            fr = frames[g]; i = g - c["start"]
            gt[f"{i + 1:06d}.jpg"] = {"gt_bbox": fr["gt_bbox"].copy(), "extra_data": dict(fr["extra_data"], clip_frame=int(i))}
        pickle.dump(gt, open(f"{dd}/{c['name']}.pkl", "wb"), protocol=4)
        shots = [[int(a), int(b) - 1] for a, b in zip(cuts, list(cuts[1:]) + [280318]) if a <= c["end"] and b - 1 >= c["start"]]
        meta = dict(c, film=FILM, imdb=IMDB, frames=c["end"] - c["start"] + 1, minutes=round((c["end"] - c["start"] + 1) / FPS / 60, 2),
                    labelled_frames=len(gt), boxes=int(sum(len(v["gt_bbox"]) for v in gt.values())),
                    ids=sorted({t for v in gt.values() for t in v["extra_data"]["gt_track_id"]}),
                    ignore_boxes=int(sum(len(v["extra_data"]["ignore_regions"]) for v in gt.values())),
                    n_shots=len(shots), fps=FPS, width=W, height=H, match_mode="iou", master_frame_range=[c["start"], c["end"]])
        json.dump(dict(meta, shots_master=shots), open(f"{dd}/{c['name']}.json", "w"), indent=1); man.append(meta)
        print(f"{c['name']:22s} master [{c['start']},{c['end']}] {meta['frames']:6d} fr ({meta['minutes']:6.1f} min) {meta['labelled_frames']:5d} labelled "
              f"{meta['boxes']:5d} boxes {len(meta['ids']):3d} ids", flush=True)
    json.dump(dict(film=FILM, imdb=IMDB, identities=idinfo, clips=man, gt_stats=d["stats"]), open(f"{FDIR}/manifest.json", "w"), indent=1)
    json.dump({FILM: f"{FDIR}/manifest.json"}, open(f"{OUT}/manifest.json", "w"), indent=1)


def check():
    """Overlays read back from the built clips (clip mp4 + GT pkl) for a few clips; asserts frame counts."""
    import cv2
    from eval import metrics as et
    man = json.load(open(f"{FDIR}/manifest.json")); idinfo = {int(k): v for k, v in man["identities"].items()}
    d = pickle.load(open(f"{WORK}/titanic_gt_frames.pkl", "rb")); frames = d["frames"]; M = Master()
    bad = 0
    for c in man["clips"]:
        n = int(cv2.VideoCapture(f"{FDIR}/{c['name']}/{c['name']}.mp4").get(cv2.CAP_PROP_FRAME_COUNT))
        if n != c["frames"]:
            print("FRAME COUNT MISMATCH", c["name"], n, c["frames"]); bad += 1
    sel = [c for c in man["clips"] if c["name"] in (f"{FILM}_bench20_00", f"{FILM}_bench20_04", f"{FILM}_bench05_20", f"{FILM}_bench01_150")]
    for c in sel:
        g = et._load_gt(f"{FDIR}/{c['name']}/{c['name']}.pkl"); raw = pickle.load(open(f"{FDIR}/{c['name']}/{c['name']}.pkl", "rb"))
        keys = sorted(g); cap = cv2.VideoCapture(f"{FDIR}/{c['name']}/{c['name']}.mp4"); tiles = []
        for k in [keys[int(t)] for t in np.linspace(0, len(keys) - 1, 4)]:
            i = int(k[:-4]) - 1; cap.set(cv2.CAP_PROP_POS_FRAMES, i); ok, img = cap.read()
            ref = M.read(c["start"] + i); diff = float(np.abs(img.astype(np.float32) - ref.astype(np.float32)).mean())
            if diff > 6:
                print("CLIP/MASTER MISMATCH", c["name"], k, diff); bad += 1
            tiles.append(draw(img, raw[k], idinfo, f"{c['name']} {k} (mp4v vs master |d|={diff:.1f})"))
        cv2.imwrite(f"{SPOT}/check_{c['name']}.jpg", np.concatenate([np.concatenate(tiles[:2], 1), np.concatenate(tiles[2:], 1)], 0), [cv2.IMWRITE_JPEG_QUALITY, 85])
    print("check problems:", bad)


L30 = 30 * ONE + 15
def titanic80():
    """The paper's Titanic subset: 3 x 30 min (new windows), 10 x 10, 30 x 5 and 37 x 1 min = 80 clips (bench_titanic80)."""
    d = pickle.load(open(f"{WORK}/titanic_gt_frames.pkl", "rb")); frames = d["frames"]
    cuts = cut_list(); ks = sorted(frames)
    b0 = int(cuts[cuts <= ks[0]].max()); b1 = int(cuts[cuts > ks[-1]].min()) - 1
    def snap(f):
        c = int(cuts[np.argmin(np.abs(cuts - f))]); return c if abs(c - f) <= L30 // 4 else int(f)
    span = b1 - b0
    new = []
    for k, frac in enumerate((1 / 6, 1 / 2, 5 / 6)):
        s = snap(int(b0 + frac * span - L30 / 2)); s = max(b0, min(s, b1 - L30)); e = snap(s + L30) - 1
        new.append(dict(name=f"{FILM}_bench30_{k:02d}", side="bench_ood", start=s, end=e))
    # write the three mp4s in one sequential pass over the master
    M = Master(); writers = {}
    by_start = {c["start"]: c for c in new}; last = max(c["end"] for c in new)
    for c in new:
        os.makedirs(f"{FDIR}/{c['name']}", exist_ok=True)
    for g in range(min(by_start), last + 1):
        img = M.read(g)
        if g in by_start:
            c = by_start[g]; mp4 = f"{FDIR}/{c['name']}/{c['name']}.mp4"
            have = int(cv2.VideoCapture(mp4).get(cv2.CAP_PROP_FRAME_COUNT)) if os.path.exists(mp4) else -1
            writers[c["name"]] = (None if have == c["end"] - c["start"] + 1 else cv2.VideoWriter(mp4 + ".tmp.mp4", cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H)), c)
        for name, (w, c) in list(writers.items()):
            if w is not None:
                w.write(img)
            if g == c["end"]:
                if w is not None:
                    w.release(); os.replace(f"{FDIR}/{name}/{name}.mp4.tmp.mp4", f"{FDIR}/{name}/{name}.mp4")
                del writers[name]
        if g % 20000 == 0:
            print("frame", g, "open", len(writers), flush=True)
    for c in new:
        dd = f"{FDIR}/{c['name']}"; gt = {}
        for g in sorted(f for f in frames if c["start"] <= f <= c["end"]):
            fr = frames[g]; i = g - c["start"]
            gt[f"{i + 1:06d}.jpg"] = {"gt_bbox": fr["gt_bbox"].copy(), "extra_data": dict(fr["extra_data"], clip_frame=int(i))}
        pickle.dump(gt, open(f"{dd}/{c['name']}.pkl", "wb"), protocol=4)
        meta = dict(c, film=FILM, imdb=IMDB, frames=c["end"] - c["start"] + 1, minutes=round((c["end"] - c["start"] + 1) / FPS / 60, 2),
                    labelled_frames=len(gt), boxes=int(sum(len(v["gt_bbox"]) for v in gt.values())), match_mode="iou", master_frame_range=[c["start"], c["end"]])
        json.dump(meta, open(f"{dd}/{c['name']}.json", "w"), indent=1); c.update(meta)
        print(f"{c['name']} master [{c['start']},{c['end']}] {meta['frames']} fr ({meta['minutes']} min) {meta['labelled_frames']} labelled {meta['boxes']} boxes", flush=True)
    # selection of the shorter windows from the built ones
    man = json.load(open(f"{FDIR}/manifest.json"))["clips"]
    def pick(tag, n):
        cand = sorted([c for c in man if c["name"].startswith(f"{FILM}_bench{tag}_") and c["labelled_frames"] >= 5], key=lambda c: c["start"])
        idx = np.unique(np.round(np.linspace(0, len(cand) - 1, n)).astype(int)); return [cand[i] for i in idx], len(cand)
    sel = {"30": new}
    for tag, n in (("10", 10), ("05", 30), ("01", 37)):
        sel[tag], avail = pick(tag, n); print(f"{tag}-min: picked {len(sel[tag])} of {avail} windows with >= 5 labelled frames")
    clips = [f"movienet/{c['name']}" for tag in ("30", "10", "05", "01") for c in sel[tag]]
    rec = {tag: [dict(name=c["name"], start=c["start"], end=c["end"], minutes=c["minutes"], labelled_frames=c["labelled_frames"]) for c in L] for tag, L in sel.items()}
    json.dump(dict(clips=clips, windows=rec, n=len(clips)), open(os.path.join(FDIR, "titanic80.json"), "w"), indent=1)
    ref = sorted(clips_of("bench_titanic80"))
    print("bench_titanic80:", len(clips), "clips; frames", sum(c["frames"] for L in sel.values() for c in L),
          "| identical to eval/splits.json" if sorted(clips) == ref else f"| DIFFERS from eval/splits.json ({len(set(clips) ^ set(ref))} clips)")


STEPS = {"decode": decode, "match": match, "cuts": cuts, "local": local, "spatial": spatial, "place": place, "offsets": offsets,
         "gt": gt_table, "build": build, "titanic80": titanic80, "check": check}

if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "-h"
    if cmd == "spot":
        spot([int(x) for x in sys.argv[2:]])
    elif cmd in STEPS:
        STEPS[cmd]()
    else:
        print(__doc__); sys.exit(0 if cmd in ("-h", "--help") else 2)
