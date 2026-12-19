# Results

Everything behind the paper's tables, from the benchmark runs of `eval.run_benchmark` (tracker outputs and ground truth are not included:
the outputs are large and the labels come from licensed datasets; `eval/README.md` describes how to obtain and prepare the data).

## Protocol

* **Strict IDF1** (headline metric): every predicted track is mapped to the labelled identity it covers most often (at least 5 matching
  frames, top identity ahead of the runner-up by 50 %), and predicted boxes are scored only on frames where that identity is labelled.
  This is needed because Hannah, TBBT and Titanic label only the named characters. Match criterion: IoU >= 0.5 (TBBT, Titanic,
  DanceTrack, PoseTrack21) or the labelled face / upper-body box inside the predicted body box (IoB >= 0.5, Hannah).
* **IDP / IDR**: ID precision / recall on the same strict-filtered predictions. IDP is undefined for a clip on which no prediction is kept.
* Tables average over clips (each tracker on the same clips); 95 % intervals are percentile bootstraps over clips (2000 resamples,
  seed 0; ablation deltas are paired).
* **Titanic** is reported on the clips with >= 50 labelled boxes (29 of 80; MovieNet labels only a few keyframes per shot, so IDF1 on
  clips with fewer labels is dominated by noise). `tables/FINAL_TABLES.md` and `tables/STRICT_VARIANTS_titanic.md` also give the mean over
  all 80 clips and the pooled score.
* **SAM 3 (GT-prompted)** is an oracle: each identity is prompted once with its first ground-truth box.
* Method names: PHALP++ (the released configuration), PHALP++ w/o memory model (hand-set memory rule instead of the learned reader),
  PHALP + face cue (`phalp.mode=face`: PHALP with the track's last face as an extra association cost; no memory bank, no shot detection),
  PHALP (original), MOTIP, MeMOTR, SambaMOTR (end-to-end trackers, released weights), SAM 3.

## Files

| path | content |
|---|---|
| `tables/PAPER_TABLES.md` / `.json` | Table 1 strict IDF1 per dataset with intervals; Table 2 IDP / IDR / strict ID switches; Table 3 Titanic by clip length; Table 4 ablation |
| `tables/FINAL_TABLES.md` / `.json` | the same per family and per Titanic clip length, plus Titanic pooled IDF1 / IDP / IDR |
| `tables/STRICT_VARIANTS_titanic.md` | Titanic under three aggregation rules (all clips / clips with >= 50 boxes / pooled) |
| `tables/report_<split>.md` / `.csv` | every metric per method and family: plain and strict IDF1 / MOTA / IDs, HOTA / DetA / AssA (TrackEval), long-range metrics (re-entry recall after absences of >= 5 s / >= 30 s, identity consistency over 30-120 s, fragments per identity, purity). Re-entry across shot cuts is in the paper's supplement ("Re-identification after an absence"); `eval.longrange_metrics` computes it for a new run |
| `tables/offline_mode.md` | PHALP++ in offline mode (`tracking_mode=offline`): strict IDF1 / ID switches / HOTA online vs offline on every benchmark and on the longest clips, oracle merges as upper bounds, clustering statistics, face-threshold sweep |
| `tables/sensitivity.md` / `.json` | hyperparameter sensitivity (`eval.sensitivity`): eight hyperparameters moved below / above their value on six 2-minute TBBT windows; strict IDF1 / MOTA / ID switches, HOTA / AssA / DetA |
| `per_clip/<split>.csv` | one row per method and clip: frames, strict and plain IDF1 / IDP / IDR / IDs / MOTA / FP / FN / precision / recall, HOTA / DetA / AssA where TrackEval ran |
| `dataset/DATASETS.md` | benchmark and training data per split and family (clips, frames, minutes, labelled frames, boxes, identities, ignore regions), by clip length, label sources, and the memory-reader training decisions |
| `dataset/clips_<split>.csv` | one row per clip: length in frames and minutes, fps, labelled frames, boxes, identities, ignore regions, match criterion, source |
| `memory_reader/` | held-out (leave-one-dataset-out) evaluation of the memory reader recipe: report, per-epoch training curves, every held-out score (`oof_scores.npz`), ROC / PR points |
| `horizon/window_idf1.json` | strict IDF1 / IDP / IDR as a function of the evaluation window on the two full TBBT episodes (`eval.horizon`) |
| `horizon/same_frames_clip_vs_full.json` | the same TBBT frame ranges scored as separate runs and inside the full-episode run (why SAM 3, prompted once, drifts) |

Splits: `bench_paper` (Hannah, TBBT, DanceTrack val; 142 clips), `bench_titanic80` (80), `bench_pt21` (PoseTrack21 val, 170),
`abl_tbbt` (the 34 TBBT clips, ablation), `train_v2` / `val_v2` (memory-reader training data; never benchmarked).

`sec_per_frame_shared_load` in the per-clip files was measured while up to 12 benchmark jobs shared 4 GPUs; it is not a speed
comparison. Controlled runtime, memory and complexity tables will be added under `timing/`.
