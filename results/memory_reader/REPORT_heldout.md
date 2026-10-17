# Memory reader: held-out evaluation (leave-one-dataset-out)

Recipe of the released checkpoint (bank_attn.pt from scripts/download_weights.py: bank_attn, decision-level CE, train_v2 + val_v2, 12 epochs, seed 0),
retrained once per fold with one of Hannah / TBBT / CHIRLA / PersonPath held out; scored only on held-out pairs (69,255 candidate pairs,
2,500 decisions). Other datasets (MOT, SportsMOT, DanceTrack, PoseTrack, AVA) are training data in every fold and are not scored.
The released checkpoint itself was trained on every clip, so these numbers describe the recipe. Reproduce with
`bash training/reproduce_reader.sh cv`; data in this folder (curves.json, oof_scores.npz, armem_*.csv).

## Candidate pairs (pair AUC / AP)

| scorer | pooled | CHIRLA | Hannah | PersonPath | TBBT | shot cut | gap >= 30 s |
|---|---|---|---|---|---|---|---|
| memory reader (bank_attn) | 0.875 / 0.899 | 0.762 / 0.495 | 0.787 / 0.509 | 0.934 / 0.386 | 0.888 / 0.932 | 0.890 | 0.846 |
| hand-set rule | 0.812 / 0.846 | 0.499 / 0.152 | 0.566 / 0.352 | 0.500 / 0.011 | 0.814 / 0.885 | 0.825 | 0.649 |
| max face similarity | 0.594 / 0.674 | 0.499 / 0.164 | 0.519 / 0.324 | 0.499 / 0.037 | 0.570 / 0.738 | 0.566 | 0.680 |

## Decisions (how the tracker uses the reader: rank the candidates of one decision, link the best if accepted)

| scorer | top-1 accuracy | link precision | link recall | top-1, gap >= 30 s |
|---|---|---|---|---|
| memory reader (bank_attn) | 0.925 | 0.937 | 0.871 | 0.882 (n=51) |
| hand-set rule | 0.846 | 0.969 | 0.774 | 0.725 (n=51) |
| max face similarity | 0.834 | 0.982 | 0.571 | 0.824 (n=51) |
