"""Dataset layout and clip resolution for the benchmark / training splits (eval/splits.json).

A clip id is ``<family>/<name>`` (e.g. ``tbbt/s01e04_m17``, ``dancetrack/dancetrack0004``, ``movienet/titanic_bench05_03``).
``resolve(clip)`` maps it to ``(source, gt_pkl, match_mode)`` under the data root ``$PHALPPP_DATA`` (default ``./data``):

    hannah/char_clips/<NNmin>/<clip>/<clip>.{mp4,pkl,json}   Hannah test / long clips (focal-character clips, face GT)
    hannah/gt_dedup/<NNmin>/<clip>/<clip>.pkl              deduplicated GT copies (eval.prepare.hannah dedup), preferred when present
    hannah/full/clips/<name>/<name>.{mp4,pkl,json}         whole-film Hannah clips (eval.prepare.hannah build)       -> hannahfull/<name>
    tbbt/clips/<name>/<name>.{mp4,pkl}                     The Big Bang Theory clips with VPCD body GT (eval.prepare.tbbt)
    movienet/clips/titanic/<name>/<name>.{mp4,pkl,json}    Titanic clips with MovieNet identity GT (eval.prepare.movienet)
    dancetrack/{train,val}/<seq>/img1, dancetrack/gt/<seq>.pkl            (eval.prepare.mot dancetrack)
    sportsmot/{train,val}/<seq>/img1, sportsmot/gt/<seq>.pkl              (eval.prepare.mot sportsmot)
    MOT17/train/<seq>/img1, MOT20/train/<seq>/img1, mot_half_gt/<seq>__h{1,2}.pkl + ranges.json   (eval.prepare.mot mothalf)
    posetrack18/images/{train,val}/<seq>, posetrack18/gt_{train,val}/<seq>.pkl                    (eval.prepare.posetrack pt18)
    posetrack21/images/val/<seq>, posetrack21/gt/<seq>.pkl                                         (eval.prepare.posetrack pt21)
    personpath22/raw_data/<vid>.mp4, personpath22/gt/<vid>.pkl                                    (eval.prepare.personpath)
    chirla/mp4/<seq>__<cam>.mp4, chirla/gt/<seq>__<cam>.pkl                                       (eval.prepare.chirla)
    ava/clips/<clip>/<clip>.{mp4,pkl}                                                              (eval.prepare.ava)

Match modes: ``iob_gt`` for the Hannah families (face / upper-body GT boxes), ``iou`` everywhere else.
"""
from __future__ import annotations

import glob
import json
import os

from phalppp.paths import data_root

HERE = os.path.dirname(os.path.abspath(__file__))
SPLITS = os.path.join(HERE, "splits.json")
HANNAH_PREFIXES = ("01min", "02min", "03min", "05min", "07min", "10min", "hannahfull")
# Optional caps for quick iteration (run_benchmark --cap); the paper numbers use full sequences.
FRAME_CAPS = {"dancetrack/": 600, "mot17/": 600, "mot20/": 900, "sportsmot/": 600, "chirla/": 4500, "personpath/": 2000, "mot17h/": 600, "mot20h/": 900}
# Frame rate per family as used for the published long-range metrics (families not listed, e.g. movienet / pt21 / the MOT halves,
# use 24 fps there; gaps are reported in seconds, so this only shifts the gap buckets marginally).
FPS = {"hannah": 23.976, "dancetrack": 20.0, "mot17": 30.0, "mot20": 25.0, "sportsmot": 25.0, "chirla": 30.0,
       "personpath": 24.0, "ava": 24.0, "tbbt": 23.976, "posetrack": 25.0}


def D(*parts):
    return os.path.join(data_root(), *parts)


def load_splits(path=SPLITS):
    return {k: v for k, v in json.load(open(path)).items() if not k.startswith("_")}


def clips_of(split_or_clip, path=SPLITS):
    """Clip ids of a split name (eval/splits.json), or a single clip id."""
    sp = load_splits(path)
    return list(sp[split_or_clip]) if split_or_clip in sp else [split_or_clip]


def dataset_of(clip):
    p = clip.split("/")[0]
    return "hannah" if p in HANNAH_PREFIXES else p


def family(clip):
    """Reporting family: hannah / tbbt / movienet / dancetrack / ...; MOT17/20 halves pooled as 'mot'."""
    f = dataset_of(clip)
    return "mot" if f in ("mot17h", "mot20h", "mot17", "mot20") else f


def clip_range(clip):
    """(start_frame, end_frame) inside the source for MOT17/20 half-sequence clips (val-half protocol), else None."""
    if clip.startswith(("mot17h/", "mot20h/")):
        r = json.load(open(D("mot_half_gt", "ranges.json")))[os.path.basename(clip)]
        return int(r[0]), int(r[1])
    return None


def _one(pattern):
    m = sorted(x for x in glob.glob(pattern) if os.path.isdir(x))
    if not m:
        raise FileNotFoundError(f"no directory matches {pattern}")
    return m[0]


def resolve(clip):
    """-> (source video / image folder, GT pkl or None, match_mode)."""
    name = os.path.basename(clip)
    if clip.startswith("hannahfull/"):
        d = D("hannah", "full", "clips", name); return f"{d}/{name}.mp4", f"{d}/{name}.pkl", "iob_gt"
    if clip.startswith("movienet/"):
        film = name.split("_", 1)[0]; d = D("movienet", "clips", film, name); return f"{d}/{name}.mp4", f"{d}/{name}.pkl", "iou"
    if clip.startswith("pt21/"):
        return D("posetrack21", "images", "val", name), D("posetrack21", "gt", f"{name}.pkl"), "iou"
    if clip.startswith("posetrack_val/"):
        return D("posetrack18", "images", "val", name), D("posetrack18", "gt_val", f"{name}.pkl"), "iou"
    if clip.startswith("posetrack/"):
        return D("posetrack18", "images", "train", name), D("posetrack18", "gt_train", f"{name}.pkl"), "iou"
    if clip.startswith(("mot17h/", "mot20h/")):
        seq = name.rsplit("__", 1)[0]; ds = "MOT17" if clip.startswith("mot17h/") else "MOT20"
        return D(ds, "train", seq, "img1"), D("mot_half_gt", f"{name}.pkl"), "iou"
    if clip.startswith("dancetrack/"):
        return os.path.join(_one(D("dancetrack", "*", name)), "img1"), D("dancetrack", "gt", f"{name}.pkl"), "iou"
    if clip.startswith("dancetrack_test/"):          # test-server sequences: tracked, not scored (trackeval_bridge --export)
        return os.path.join(_one(D("dancetrack", "test*", name)), "img1"), None, "iou"
    if clip.startswith("sportsmot/"):
        return os.path.join(_one(D("sportsmot", "*", name)), "img1"), D("sportsmot", "gt", f"{name}.pkl"), "iou"
    if clip.startswith("sportsmot_test/"):
        return D("sportsmot", "test", name, "img1"), None, "iou"
    if clip.startswith("tbbt/"):
        d = D("tbbt", "clips", name); return f"{d}/{name}.mp4", f"{d}/{name}.pkl", "iou"
    if clip.startswith("personpath/"):
        return D("personpath22", "raw_data", f"{name}.mp4"), D("personpath22", "gt", f"{name}.pkl"), "iou"
    if clip.startswith("chirla/"):
        return D("chirla", "mp4", f"{name}.mp4"), D("chirla", "gt", f"{name}.pkl"), "iou"
    if clip.startswith("ava/"):
        d = D("ava", "clips", name); return f"{d}/{name}.mp4", f"{d}/{name}.pkl", "iou"
    if clip.split("/")[0] in HANNAH_PREFIXES:      # Hannah focal-character clips, e.g. 01min/C135_MICKEY_s13
        dd = D("hannah", "gt_dedup", clip, f"{name}.pkl")
        gt = dd if os.path.isfile(dd) else D("hannah", "char_clips", clip, f"{name}.pkl")
        return D("hannah", "char_clips", clip, f"{name}.mp4"), gt, "iob_gt"
    raise ValueError(f"unknown clip family: {clip!r}")


def pred_name(source):
    """File name of the tracker's results pkl for a source (track.py / the adapters: demo_<video or folder name>.pkl)."""
    s = os.path.normpath(source)
    return f"demo_{os.path.basename(s) if os.path.isdir(s) else os.path.splitext(os.path.basename(s))[0]}.pkl"


def fps_for(clip):
    """Frame rate of a clip: seqinfo.ini for MOT-style folders, dataset summaries, else the family default."""
    import re
    ds = dataset_of(clip)
    if ds in ("mot17", "mot20", "dancetrack", "sportsmot"):
        try:
            ini = os.path.join(os.path.dirname(resolve(clip)[0].rstrip("/")), "seqinfo.ini")
            m = re.search(r"frameRate\s*=\s*([\d.]+)", open(ini).read())
            if m:
                return float(m.group(1))
        except Exception:
            pass
    if ds == "personpath":
        try:
            return float(json.load(open(D("personpath22", "gt", "summary.json")))[os.path.basename(clip)]["fps"])
        except Exception:
            pass
    if ds == "ava":
        try:
            return float(json.load(open(D("ava", "clips", "manifest.json")))[os.path.basename(clip)]["fps"])
        except Exception:
            pass
    return FPS.get(ds, 24.0)
