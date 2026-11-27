# Offline mode (`tracking_mode=offline`)

PHALP++ followed by the offline identity clustering of `phalppp/offline.py`, on the paper's benchmarks. The clustering reads the
results file of the online run (`python -m phalppp.offline`); no tracker was run again, so the boxes are those of the online rows in
`PAPER_TABLES.md`. Strict IDF1 (%, mean over clips), strict ID switches (summed over clips), HOTA (TrackEval; Hannah with the
intersection-over-GT-box criterion, Titanic on labelled keyframes). Number of clips in brackets.

The method and every value in `offline.*` were chosen on clips outside the benchmarks (the `val_v2` split tracked by PHALP++ with a
reader trained on `train_v2` only, and the `train_v2` clips with faces); the benchmarks were scored once with the frozen
configuration. The oracle rows use the ground truth and are upper bounds: every track is given to the labelled person it covers
most often, and all tracks of a person get one id.

## Benchmarks

| | TBBT (34) IDF1 | IDs | HOTA | Hannah (82) IDF1 | IDs | HOTA | Titanic (29) IDF1 | IDs | HOTA | PoseTrack21 (170) IDF1 | IDs | HOTA | DanceTrack (25) IDF1 | IDs | HOTA |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PHALP++, `tracking_mode=online` (the paper's main results) | 77.8 | 799 | 55.5 | 78.2 | 2321 | 62.4 | 36.1 | 150 | 30.2 | 72.4 | 398 | 62.3 | 59.6 | 1212 | 55.1 |
| `tracking_mode=offline offline.appearance=false` (faces only) | 92.1 | 415 | 61.1 | 89.2 | 920 | 67.5 | 61.8 | 43 | 40.2 | 71.6 | 345 | 62.2 | 62.7 | 1088 | 56.9 |
| `tracking_mode=offline` (released: faces, then appearance) | 93.2 | 295 | 61.5 | 90.3 | 820 | 67.5 | 64.3 | 52 | 41.9 | 71.4 | 311 | 62.3 | 62.9 | 1074 | 57.1 |
| oracle merge of the tracks that hold a face | 93.7 | 275 | 61.8 | 91.5 | 674 | 68.0 | 67.9 | 24 | 42.9 | 72.9 | 346 | 62.5 | 64.2 | 1065 | 57.2 |
| oracle merge of all tracks | 95.3 | 73 | 62.6 | 94.5 | 312 | 69.1 | 77.3 | 22 | 49.5 | 74.5 | 201 | 63.3 | 67.1 | 935 | 58.4 |

## Longest clips

| | TBBT 20 min (2) IDF1 | IDs | HOTA | Hannah 20 min (2) IDF1 | IDs | HOTA | Titanic 30 min (3) IDF1 | IDs | HOTA |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PHALP++, `tracking_mode=online` (the paper's main results) | 48.9 | 291 | 40.9 | 55.3 | 499 | 49.6 | 22.0 | 48 | 20.7 |
| `tracking_mode=offline offline.appearance=false` (faces only) | 91.3 | 122 | 57.9 | 88.3 | 167 | 65.3 | 51.8 | 17 | 32.8 |
| `tracking_mode=offline` (released: faces, then appearance) | 92.1 | 87 | 58.3 | 89.0 | 152 | 65.3 | 54.5 | 20 | 33.9 |
| oracle merge of the tracks that hold a face | 92.4 | 87 | 58.6 | 90.6 | 138 | 66.4 | 60.3 | 8 | 36.9 |
| oracle merge of all tracks | 94.2 | 22 | 59.5 | 92.6 | 68 | 67.0 | 71.9 | 6 | 44.3 |

## The clustering in numbers

| | clips | tracks | with a usable face | face merges | attached by appearance | identities formed from several tracks | of these, mixing two labelled people | clips better / worse (strict IDF1) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| TBBT | 34 | 2685 | 1001 | 419 | 311 | 222 | 31 | 32 / 0 |
| Hannah | 82 | 2556 | 1359 | 424 | 141 | 158 | 34 | 65 / 1 |
| Titanic | 29 | 10964 | 3761 | 1841 | 664 | 468 | 35 | 27 / 1 |
| PoseTrack21 | 170 | 2030 | 858 | 92 | 48 | 55 | 16 | 29 / 32 |
| DanceTrack | 25 | 567 | 305 | 74 | 5 | 10 | 2 | 18 / 3 |
| TBBT 20 min | 2 | 765 | 246 | 144 | 98 | 51 | 13 | 2 / 0 |
| Hannah 20 min | 2 | 389 | 191 | 90 | 23 | 24 | 8 | 2 / 0 |
| Titanic 30 min | 3 | 3547 | 1088 | 595 | 218 | 113 | 11 | 3 / 0 |

On PoseTrack21 the offline mode is slightly worse than the online tracker: the clips are a few seconds long and the faces are small,
so a face similarity just above the threshold is less reliable. The mode is meant for long edited video.

## Face threshold `offline.tau` (reported only; 0.30 was fixed before the benchmarks were scored)

| tau | TBBT IDF1 | IDs | Hannah IDF1 | IDs | Titanic IDF1 | IDs | PoseTrack21 IDF1 | IDs | DanceTrack IDF1 | IDs |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.15 | 93.0 | 261 | 88.5 | 535 | 63.9 | 51 | 70.8 | 285 | 62.5 | 1062 |
| 0.20 | 93.1 | 270 | 89.7 | 628 | 63.9 | 50 | 71.1 | 301 | 62.3 | 1050 |
| 0.25 | 93.2 | 278 | 89.9 | 759 | 64.3 | 50 | 71.4 | 309 | 62.3 | 1055 |
| 0.30 (released) | 93.2 | 295 | 90.3 | 820 | 64.3 | 52 | 71.4 | 311 | 62.9 | 1074 |
| 0.35 | 93.1 | 306 | 90.2 | 856 | 64.1 | 50 | 71.9 | 322 | 62.9 | 1085 |
| 0.40 | 93.2 | 312 | 90.2 | 885 | 63.5 | 49 | 72.3 | 325 | 62.9 | 1092 |
| 0.45 | 93.1 | 328 | 90.2 | 915 | 63.0 | 48 | 72.3 | 326 | 62.9 | 1102 |
| 0.50 | 93.1 | 330 | 89.5 | 929 | 62.4 | 48 | 72.2 | 334 | 62.8 | 1107 |
| 0.55 | 92.4 | 340 | 89.1 | 926 | 62.4 | 48 | 72.3 | 337 | 62.8 | 1107 |
| 0.60 | 92.3 | 357 | 89.0 | 943 | 62.0 | 48 | 72.4 | 340 | 62.6 | 1115 |
| online | 77.8 | 799 | 78.2 | 2321 | 36.1 | 150 | 72.4 | 398 | 59.6 | 1212 |
