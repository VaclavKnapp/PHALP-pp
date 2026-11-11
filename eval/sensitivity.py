#!/usr/bin/env python
"""Hyperparameter sensitivity study (supplement): the released configuration with ONE hyperparameter moved below / above its value.

    python -m eval.sensitivity run [--gpus 0] [--jobs-per-gpu 4]     # 16 variants x 6 clips through eval.run_benchmark
    python -m eval.sensitivity hota                                  # HOTA / DetA / AssA of every run (TrackEval, eval.trackeval_bridge)
    python -m eval.sensitivity report                                # table -> $PHALPPP_WORK/reports/sensitivity.{md,json}

The paper's table is in results/tables/sensitivity.{md,json}.

Data: six 2-minute TBBT windows (three per episode: early, middle, late).  The baseline is the benchmark run of row ``ours``
(``python -m eval.run_benchmark --row ours --split abl_tbbt``); tracking is deterministic, so every difference comes from the
changed value.  Nothing is selected on these numbers.

The rule thresholds tau_f and tau_a are constants of the memory-reader code; they are moved with the environment variables
ARMEM_TAU_FACE_CUT / ARMEM_TAU_FACE_REID / ARMEM_TAU_APPE_CUT (phalppp/armem/online.py), which change the gate only."""
import argparse, json, os, subprocess, sys

from phalppp.paths import work_dir

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); RUNS = work_dir("runs")
CLIPS = [f"tbbt/s01e0{e}_w02_0{k}" for k in (1, 4, 8) for e in (4, 6)]
# (parameter, value in the paper, [(variant, value, overrides, environment)])
STUDY = [
    ("tau_p: reader probability to accept a link", "0.30", [("taup020", "0.20", ["armem.p_cut=0.20", "armem.p_reid=0.20"], {}),
                                                             ("taup040", "0.40", ["armem.p_cut=0.40", "armem.p_reid=0.40"], {})]),
    ("tau_f: face threshold at a boundary, at re-identification", "0.30, 0.40",
     [("taufm05", "0.25, 0.35", [], dict(ARMEM_TAU_FACE_CUT="0.25", ARMEM_TAU_FACE_REID="0.35")),
      ("taufp05", "0.35, 0.45", [], dict(ARMEM_TAU_FACE_CUT="0.35", ARMEM_TAU_FACE_REID="0.45"))]),
    ("beta_F: face factor weight", "4", [("betaf2", "2", ["face.beta_face=2.0"], {}), ("betaf8", "8", ["face.beta_face=8.0"], {})]),
    ("tau_y: young-track absorption threshold", "0.45", [("tauy040", "0.40", ["memory.merge_face_sim_threshold=0.40"], {}),
                                                          ("tauy050", "0.50", ["memory.merge_face_sim_threshold=0.50"], {})]),
    ("tau_a: appearance threshold (boundary, no usable face)", "0.50", [("taua040", "0.40", [], dict(ARMEM_TAU_APPE_CUT="0.40")),
                                                                         ("taua060", "0.60", [], dict(ARMEM_TAU_APPE_CUT="0.60"))]),
    ("delta_x: exclusive admission margin", "0.15", [("dx010", "0.10", ["facefix.exclusive_margin=0.10"], {}),
                                                      ("dx020", "0.20", ["facefix.exclusive_margin=0.20"], {})]),
    ("TransNetV2 boundary probability", "0.3", [("shot020", "0.2", ["shots.transnet_th=0.2"], {}), ("shot050", "0.5", ["shots.transnet_th=0.5"], {})]),
    ("T_lost: frames unseen before retirement", "200", [("tlost100", "100", ["phalp.max_age_track=100"], {}),
                                                         ("tlost400", "400", ["phalp.max_age_track=400"], {})]),
]


def run(args):
    for _, _, variants in STUDY:
        for v, _, ov, env in variants:
            cmd = [sys.executable, "-m", "eval.run_benchmark", "--row", "ours", "--variant", f"sens_{v}", "--split", "abl_tbbt", "--clips", *CLIPS,
                   "--gpus", args.gpus, "--jobs-per-gpu", str(args.jobs_per_gpu)] + (["--dry-run"] if args.dry_run else []) + (["--"] + ov if ov else [])
            print(f"== sens_{v}: {' '.join(ov)} {env if env else ''}", flush=True)
            subprocess.call(cmd, cwd=ROOT, env=dict(os.environ, **env))


def agg(variant):
    """means over the six clips: strict IDF1 / MOTA (eval.json), HOTA / DetA / AssA (trackeval.json, all predictions); totals: strict ID switches"""
    try:
        E = [json.load(open(os.path.join(RUNS, variant, c, "eval.json"))) for c in CLIPS]
    except OSError:
        return None
    if any(e.get("IDF1_strict") is None for e in E):
        return None
    m = lambda k: sum(e[k] for e in E) / len(E)
    d = dict(idf1=100 * m("IDF1_strict"), mota=100 * m("MOTA_strict"), ids=sum(e["IDs_strict"] for e in E), per_clip=[100 * e["IDF1_strict"] for e in E])
    try:
        T = [json.load(open(os.path.join(RUNS, variant, c, "trackeval.json"))) for c in CLIPS]
        d.update({k.lower(): sum(t[k] for t in T) / len(T) for k in ("HOTA", "DetA", "AssA")})
    except OSError:
        pass
    return d


def hota(args):
    """HOTA / DetA / AssA with TrackEval (eval.trackeval_bridge) for the baseline and every finished variant"""
    for v in [args.baseline] + [f"sens_{v}" for _, _, variants in STUDY for v, _, _, _ in variants]:
        a = agg(v)
        if a is not None and "hota" not in a:
            subprocess.call([sys.executable, "-m", "eval.trackeval_bridge", "--variant", v, "--split", "abl_tbbt", "--clips", *CLIPS], cwd=ROOT)


def report(args):
    base = agg(args.baseline)
    if base is None:
        sys.exit(f"baseline runs missing: python -m eval.run_benchmark --row ours --split abl_tbbt --clips {' '.join(CLIPS)}")
    out = dict(clips=CLIPS, baseline=base, parameters=[]); g = lambda a, k: f"{a[k]:.1f}" if k in a else "--"
    L = ["# Hyperparameter sensitivity: six 2-minute TBBT windows, one hyperparameter of the released configuration moved at a time\n",
         "Strict IDF1 / MOTA: means over the clips; ID switches: total (strict); HOTA / AssA / DetA: TrackEval on all predictions, means over the clips.\n",
         "| parameter | paper | value | strict IDF1 | change | strict MOTA | ID switches | HOTA | AssA | DetA | clips better / worse |", "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
         f"| released configuration | | | {base['idf1']:.1f} | | {base['mota']:.1f} | {base['ids']} | {g(base, 'hota')} | {g(base, 'assa')} | {g(base, 'deta')} | |"]
    for name, default, variants in STUDY:
        row = dict(parameter=name, default=default, values=[])
        for v, lab, _, _ in variants:
            a = agg(f"sens_{v}")
            if a is None:
                L.append(f"| {name} | {default} | {lab} | (not run) | | | | | | | |"); continue
            b = sum(x > y + 1e-9 for x, y in zip(a["per_clip"], base["per_clip"])); w = sum(x < y - 1e-9 for x, y in zip(a["per_clip"], base["per_clip"]))
            row["values"].append(dict(variant=v, value=lab, better=b, worse=w, **a))
            L.append(f"| {name} | {default} | {lab} | {a['idf1']:.1f} | {a['idf1'] - base['idf1']:+.1f} | {a['mota']:.1f} | {a['ids']} | {g(a, 'hota')} | {g(a, 'assa')} | {g(a, 'deta')} | {b} / {w} |")
        out["parameters"].append(row)
    d = work_dir("reports"); os.makedirs(d, exist_ok=True)
    json.dump(out, open(os.path.join(d, "sensitivity.json"), "w"), indent=1); open(os.path.join(d, "sensitivity.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["run", "hota", "report"])
    ap.add_argument("--gpus", default="0"); ap.add_argument("--jobs-per-gpu", type=int, default=4)
    ap.add_argument("--baseline", default="ours", help="variant folder of the released configuration under $PHALPPP_WORK/runs")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    dict(run=run, hota=hota, report=report)[a.action](a)
