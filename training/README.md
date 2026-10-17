# Training the memory reader

The released model's only trained component specific to PHALP++ is the **memory reader** (`bank_attn`, `phalppp/armem/model.py`): an
attention model that reads a track's face / body-appearance memory bank and scores it against a detection at shot cuts and
re-identification. All other weights are third-party (scripts/download_weights.py). The released checkpoint
(`$PHALPPP_CACHE/phalppp/bank_attn.pt`, decision threshold tau 0.231) and its appearance basis (`appe_pca_clipreid.npz`) come from
the pipeline below, trained on `train_v2 + val_v2` (eval/splits.json).

Requirements: the training-side datasets under `$PHALPPP_DATA` (eval/README.md: Hannah, TBBT, PoseTrack18, DanceTrack, SportsMOT,
MOT17 / MOT20, PersonPath22, CHIRLA, AVA) and the model weights. Outputs go to `$PHALPPP_WORK` (default `./work`).
`bash training/reproduce_reader.sh` runs every step (`GPUS=0,1,2,3`; one step: `bash training/reproduce_reader.sh train`).

| step | command | output |
|---|---|---|
| 1. collection runs: the released configuration without the reader and with PHALP's HMAR body appearance, full length | `python -m eval.run_benchmark --row ours --variant collect --split train_v2 --gpus 0,1,2,3 -- armem.model=null appearance.name=hmar memory.reid_use_appe=false` (and `--split val_v2`) | `$PHALPPP_WORK/runs/collect/<clip>/results/demo_<name>.pkl` |
| 2. identity-labelled observation streams | `python -m training.build_sequences --variant collect --split train_v2 --out $PHALPPP_WORK/armem/seqs --pca $PHALPPP_WORK/armem/appe_pca_hmar.npz --pca-fit-clips 80`, then the same with `--split val_v2` (no `--pca-fit-clips`) | `armem/seqs/<clip>.npz` (348 streams) |
| 3. CLIP-ReID features of every observation (GPU) | `python -m training.add_reid_feats --seqs $PHALPPP_WORK/armem/seqs --out $PHALPPP_WORK/armem/reid_raw --model clipreid_msmt17_sie [--shard i --nshard n]` | `armem/reid_raw/<clip>.npz` |
| 4. appearance PCA-96 fitted on train_v2 + re-id streams | `python -m training.make_reid_seqs --seqs $PHALPPP_WORK/armem/seqs --raw $PHALPPP_WORK/armem/reid_raw --out $PHALPPP_WORK/armem/seqs_clipreid --pca $PHALPPP_WORK/armem/appe_pca_clipreid.npz --fit-split train_v2` | `armem/appe_pca_clipreid.npz`, `armem/seqs_clipreid/` |
| 5. reader training, released recipe | `python -m training.train_armem --models bank_attn --loss ce --folds dataset --fold-datasets hannah,tbbt,chirla,personpath --vcut 1.0 --eval mem --epochs 12 --gt-keep-frac 0.25 --syn-gaps 8 --split train_v2,val_v2 --final-only --seqs $PHALPPP_WORK/armem/seqs_clipreid --appe-pca $PHALPPP_WORK/armem/appe_pca_clipreid.npz --out $PHALPPP_WORK/armem/final` | `armem/final/bank_attn.pt` (+ copy of the PCA basis, `report.md`) |
| 5b. held-out evaluation + curves (supplement) | the step-5 command without `--final-only`, with `--curves --out $PHALPPP_WORK/armem/final_cv`, then `python -m training.plot_curves --cv $PHALPPP_WORK/armem/final_cv` | `armem/final_cv/{report.md,curves.json,oof_scores.npz}`, `armem/final_cv/supp/armem_*.{pdf,png,csv}` |
| 6. use it | `python track.py --video clip.mp4 armem.model=$PHALPPP_WORK/armem/final/bank_attn.pt armem.appe_pca=$PHALPPP_WORK/armem/final/appe_pca_clipreid.npz` (or copy both files to `$PHALPPP_CACHE/phalppp/`) | |

Recipe details (`training/train_armem.py`): decisions = every labelled detection that PHALP++'s memory stage has to explain (a shot cut
or a re-entry), candidates = every identity history seen before it, keyed both by the ground-truth identity (clean memories) and by
the tracker's own ids (the deployment distribution); the PHALP++ memory bank is re-simulated exactly for every candidate. Loss: a
softmax over [candidates, NEW] per decision (`--loss ce`); 25 % of the short-gap continuations kept (`--gt-keep-frac`), every non-cut
decision also copied as a geometry-neutral cut (`--vcut 1.0`), 8 synthetic 5-60 s gaps per identity and clip (`--syn-gaps`), 12 epochs,
AdamW 2e-3 with a one-cycle schedule, seed 0. `--final-only` trains on all clips and stores the decision-level F1-optimal threshold of
the training decisions as `tau` (0.231 for the released model; the released configuration sets its own acceptance `armem.p_cut =
armem.p_reid = 0.30`, chosen on val_v2). Without `--final-only` the script trains one model per fold of `--fold-datasets` (leave-one-dataset-out) and
reports held-out AUC / AP and decision outcomes; this is the evaluation of the recipe (the released checkpoint itself has seen every
clip, so a `--final-only` run reports no learned-model numbers). `--curves` additionally logs, per fold and epoch, the training loss
and the held-out decision cross-entropy and pair AUC (monitoring only; the epoch count is fixed at 12) and saves every held-out score
(`oof_scores.npz`), from which `training.plot_curves` draws the supplementary figures. Note that the loss ranks the candidates of one
decision against each other (how the tracker uses the reader); pair AUC also compares scores across decisions, so the decision-level
top-1 accuracy and link precision / recall are the more faithful measures.

Expect minor numerical differences from the released checkpoint when retraining on different hardware / library versions (GPU
nondeterminism in training and in the collection runs).
