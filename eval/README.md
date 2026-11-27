# Evaluation

Everything here runs from the repository root as `python -m eval.<module>`. Two environment variables set the locations:

| variable | default | content |
|---|---|---|
| `PHALPPP_DATA` | `./data` | datasets: sources (videos / image folders) and ground-truth pkls, layout below |
| `PHALPPP_WORK` | `./work` | tracker outputs (`runs/<variant>/<clip>/`), `runs/results.csv`, `longrange/`, `trackeval/`, `reports/` |

## Modules

| module | purpose |
|---|---|
| `eval.metrics` | IDF1 / MOTA / IDs / FP / FN (motmetrics) for one prediction / GT pair; match criteria `iou`, `iob_gt` (face / upper-body GT inside a body box: Hannah), `iob_head`; the **strict GT-only protocol** (`--gt-only-strict`); optional overlay video |
| `eval.run_benchmark` | runs one tracker row (`--row ours`, baselines, the paper ablation rows `abl_*` on split `abl_tbbt`) (PHALP++ variants through `track.py`, baselines through `baselines/run_<name>.py`) on every clip of a split, one job per clip on a GPU pool, and scores each clip (plain, strict, head-zone strict) |
| `eval.longrange_metrics` | re-entry recall after >= 1 / 5 / 30 s absences and across shot cuts, identity consistency vs. temporal distance, fragments per identity, purity |
| `eval.trackeval_bridge` | HOTA / DetA / AssA / IDF1 / MOTA with the official TrackEval code (per clip and pooled per dataset); test-server export |
| `eval.strict_variants` | strict IDF1 of several rows under three aggregation rules (per-clip mean, mean over clips with >= N labels, pooled) |
| `eval.horizon` | strict IDF1 / IDP / IDR as a continuous function of the evaluation window, from windows of the full-episode runs (paper figure on TBBT); the whole-episode window reproduces `eval.json` |
| `eval.sensitivity` | hyperparameter sensitivity study: the released configuration with one hyperparameter moved below / above its value (reader acceptance, face / appearance thresholds, face weight, young-track threshold, exclusive margin, shot threshold, retirement time) on six 2-minute TBBT windows; `run`, then `report` |
| `eval.paper_figures` | the paper tables (strict IDF1 with 95 % clip-bootstrap intervals, IDP / IDR / ID switches, Titanic by length, ablation with paired intervals) and figures |
| `eval.report` | the benchmark tables (per family: IDF1 / IDs first, strict metrics for the long-range sets, HOTA, long-range metrics) |
| `eval.datasets` | data layout, split loading, `resolve(clip) -> (source, gt_pkl, match_mode)` |
| `eval.prepare.*` | dataset preparation (below) |

TrackEval is not on PyPI; install the commit used for the paper in the evaluation environment:
`pip install "git+https://github.com/JonathonLuiten/TrackEval.git@12c8791b303e0a0b50f753af204249e622d0281a"`.

## Splits (`eval/splits.json`)

| split | clips | content |
|---|---:|---|
| `bench_paper` | 142 | main benchmark: Hannah (75 whole-film windows of 20/10/5/2/1 min over the first 40 min of the film + 6 test / 2 long focal-character clips), TBBT (34: s01e04 / s01e06 full episodes, 2- and 5-min windows, 3-min clips), DanceTrack val (25) |
| `bench_titanic80` | 80 | out-of-distribution film: Titanic with MovieNet identity labels, 3 x 30 + 10 x 10 + 30 x 5 + 37 x 1 min |
| `bench_pt21` | 170 | PoseTrack21 MOT-task validation |
| `abl_tbbt` | 34 | ablation: the TBBT clips of `bench_paper` |
| `train_v2` | 307 | training data of the memory reader (Hannah whole-film training clips, TBBT s01e01/e02, PoseTrack18 train, DanceTrack / SportsMOT train, MOT17 / MOT20 first halves, PersonPath22 train, CHIRLA train, AVA) |
| `val_v2` | 41 | held-out slice of the training side, used only to select the configuration |

No benchmark clip shares frames with a training / validation clip (Hannah: the benchmark is the first ~40 min of the film, training
clips come from the rest minus every shot touching a benchmark clip; TBBT: different episodes; DanceTrack / PoseTrack: official splits).

## Data layout and preparation

Clip ids are `<family>/<name>`. Every preparation step writes PHALP-format GT pkls
(`{frame_name: {"gt_bbox": (N,4) xywh, "extra_data": {"gt_track_id": [...], "ignore_regions": [...]}}}`).

| family | obtain | place under `$PHALPPP_DATA` | prepare |
|---|---|---|---|
| Hannah (`hannahfull/`, `01min/` ... `10min/`) | annotations: the Technicolor (InterDigital) *Hannah* dataset; the film *Hannah and Her Sisters* on DVD (title `A1_t00`); the 8 focal-character test / long clips are distributed with the paper's evaluation data | `hannah/A1_t00.mkv`, `hannah/Annotations/`, `hannah/char_clips/<NNmin>/<clip>/` | `python -m eval.prepare.hannah dedup`, then `master`, `calibrate`, `build`, `fix_cut_frames` (`check` for overlays) |
| TBBT (`tbbt/`) | VPCD labels (Video Person-Clustering Dataset, VGG Oxford: `VPCD_Release1/TBBT.pk`); *The Big Bang Theory* season 1 Blu-ray titles and the same titles cut into per-shot scene files | `tbbt/VPCD_Release1/TBBT.pk`, `tbbt/raw/S01/*DISC 1_t0[0-8].mkv`, `tbbt/scenes/` | `python -m eval.prepare.tbbt all` (scene_cuts, sample, fit, clips, lagfix, full, windows, dark) |
| Titanic (`movienet/`) | MovieNet (movienet.github.io; OpenXLab `OpenDataLab/MovieNet`): `annotation/tt0120338.json`, `meta/tt0120338.json`, the film's 240p keyframes; *Titanic* on DVD (two discs) | `movienet/annotation/`, `movienet/meta/`, `movienet/keyframes/tt0120338/`, `movienet/dvd/disc{1,2}.mkv` | `python -m eval.prepare.movienet <step>` for decode, match, cuts, local, spatial, place, offsets, gt, build, titanic80 |
| DanceTrack | github.com/DanceTrack/DanceTrack | `dancetrack/{train1,train2,val}/<seq>/` (any `train*` folder name works) | `python -m eval.prepare.mot dancetrack` |
| SportsMOT | github.com/MCG-NJU/SportsMOT | `sportsmot/{train,val}/<seq>/` | `python -m eval.prepare.mot sportsmot` |
| MOT17 / MOT20 halves (`mot17h/`, `mot20h/`) | motchallenge.net | `MOT17/train/MOT17-*-FRCNN/`, `MOT20/train/MOT20-*/` | `python -m eval.prepare.mot mothalf` |
| PoseTrack18 (`posetrack/`) | posetrack.net | `posetrack18/images/{train,val}/<seq>/`, `posetrack18/annotations/{train,val}/<seq>.json` | `python -m eval.prepare.posetrack pt18` |
| PoseTrack21 (`pt21/`) | github.com/anDoer/PoseTrack21 (MOT task) | `posetrack21/posetrack_mot/mot/val/<seq>/`, `posetrack21/images/val/<seq>/` | `python -m eval.prepare.posetrack pt21` |
| PersonPath22 (`personpath/`) | github.com/amazon-science/tracking-dataset | `personpath22/annotation/`, `personpath22/raw_data/<vid>.mp4` | `python -m eval.prepare.personpath` |
| CHIRLA (`chirla/`) | see the dataset's official page | `chirla/videos/<seq>/<camera>.avi`, `chirla/annotations/<seq>/<camera>.json` | `python -m eval.prepare.chirla gt` and `transcode` |
| AVA (`ava/`) | research.google.com/ava (v2.2 val) | `ava/videos/`, `ava/annotations/ava_val_v2.2.csv` | `python -m eval.prepare.ava` |

The benchmark needs Hannah, TBBT, DanceTrack val, Titanic and PoseTrack21; the other datasets are training data of the memory reader
(training/README.md). The `master` (Hannah), `scene_cuts` (TBBT) and `decode` (MovieNet) steps are the ffmpeg / file-list conversions
described in their docstrings; check the frame counts they print against the ones stated there before building clips.

## Reproducing the paper tables

```bash
export PHALPPP_DATA=/path/to/data PHALPPP_WORK=/path/to/work
for split in bench_paper bench_titanic80 bench_pt21; do
  for row in ours noarmem face vanilla; do python -m eval.run_benchmark --row $row --split $split --gpus 0,1,2,3; done
  for row in memotr sambamotr motip sam3_gtinit; do python -m eval.run_benchmark --row $row --split $split --gpus 0,1,2,3; done  # baselines/README.md
  for row in ours noarmem face vanilla memotr sambamotr motip sam3_gtinit; do
    python -m eval.longrange_metrics --variant $row --split $split
    python -m eval.trackeval_bridge --variant $row --split $split          # HOTA (box-GT families; Hannah is scored with eval.metrics only)
  done
  python -m eval.report --split $split --variants ours noarmem face vanilla memotr sambamotr motip sam3_gtinit
done
python -m eval.strict_variants --prefix movienet/titanic_bench          # Titanic strict IDF1 aggregation rules
```

**Offline mode** (`results/tables/offline_mode.md`). `--row ours_offline` tracks with `tracking_mode=offline`. To reuse the
predictions of `--row ours` instead of tracking again, cluster each results file and score with `--rescore`:

```bash
R=$PHALPPP_WORK/runs
(cd $R/ours && find . -name 'demo_*.pkl') | while read p; do
  mkdir -p "$R/ours_offline/$(dirname "$p")" && python -m phalppp.offline "$R/ours/$p" "$R/ours_offline/$p"; done
python -m eval.run_benchmark --row ours_offline --split bench_paper --rescore
```

Per-clip results land in `$PHALPPP_WORK/runs/<row>/<clip>/eval.json` (IDF1 / MOTA / IDs / FP / FN, `*_strict`, `*_head`), the tables
in `$PHALPPP_WORK/reports/`. Long sequences are tracked in full (`--cap` only for quick iterations). Clips that already have an
`eval.json` are skipped, so an interrupted run resumes; `--rescore` re-scores existing predictions without tracking.
Hannah, TBBT and Titanic are sparsely labelled (named characters only): their headline numbers are the strict GT-only metrics.
