# Datasets: benchmark clips and memory-reader training data

One row per clip in clips_<split>.csv. Frames = frames of the clip; labelled frames = frames with at least one
labelled box; identities = distinct labelled identities in the clip (summed over clips in the tables below). Durations at the source frame rate.

## bench_paper (142 clips)

| family | clips | frames | minutes | longest clip (min) | labelled frames | boxes | identities | ignore regions | match |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| hannah | 83 | 320,943 | 223.1 | 20.4 | 238,812 | 504,879 | 950 | 1,750 | iob_gt |
| tbbt | 34 | 190,911 | 132.7 | 20.5 | 178,024 | 330,251 | 344 | 203 | iou |
| dancetrack | 25 | 25,508 | 21.2 | 2.0 | 25,508 | 225,148 | 273 | 0 | iou |
| **total** | 142 | 537,362 | 377.0 | | 442,344 | 1,060,278 | 1,567 | 1,953 | |

By clip length (bench_paper):

| family | length (min) | clips | frames | labelled frames | boxes | identities per clip (mean) |
|---|---:|---:|---:|---:|---:|---:|
| hannah | 1 | 46 | 65,598 | 48,517 | 104,692 | 6.9 |
| hannah | 2 | 21 | 60,387 | 44,801 | 91,544 | 9.4 |
| hannah | 5 | 9 | 64,679 | 48,987 | 111,878 | 19.7 |
| hannah | 10 | 5 | 71,876 | 53,583 | 108,502 | 31.2 |
| hannah | 20 | 2 | 58,403 | 42,924 | 88,263 | 51.0 |
| tbbt | 2 | 20 | 57,540 | 54,062 | 100,480 | 7.8 |
| tbbt | 3 | 4 | 17,264 | 15,020 | 27,612 | 9.0 |
| tbbt | 5 | 8 | 57,544 | 54,064 | 100,482 | 12.1 |
| tbbt | 20 | 2 | 58,563 | 54,878 | 101,677 | 28.0 |

## bench_titanic80 (80 clips)

| family | clips | frames | minutes | longest clip (min) | labelled frames | boxes | identities | ignore regions | match |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| movienet | 80 | 534,196 | 371.3 | 30.1 | 3,302 | 4,333 | 329 | 1,585 | iou |
| **total** | 80 | 534,196 | 371.3 | | 3,302 | 4,333 | 329 | 1,585 | |

By clip length (bench_titanic80):

| family | length (min) | clips | frames | labelled frames | boxes | identities per clip (mean) |
|---|---:|---:|---:|---:|---:|---:|
| movienet | 1 | 37 | 51,980 | 431 | 590 | 2.8 |
| movienet | 5 | 30 | 215,566 | 1,247 | 1,680 | 4.7 |
| movienet | 10 | 10 | 137,198 | 869 | 1,116 | 5.7 |
| movienet | 30 | 3 | 129,452 | 755 | 947 | 9.3 |

## bench_pt21 (170 clips)

| family | clips | frames | minutes | longest clip (min) | labelled frames | boxes | identities | ignore regions | match |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| pt21 | 170 | 20,161 | 11.3 | 0.1 | 19,935 | 136,146 | 1,878 | 13,863 | iou |
| **total** | 170 | 20,161 | 11.3 | | 19,935 | 136,146 | 1,878 | 13,863 | |

## abl_tbbt (34 clips)

| family | clips | frames | minutes | longest clip (min) | labelled frames | boxes | identities | ignore regions | match |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| tbbt | 34 | 190,911 | 132.7 | 20.5 | 178,024 | 330,251 | 344 | 203 | iou |
| **total** | 34 | 190,911 | 132.7 | | 178,024 | 330,251 | 344 | 203 | |

## train_v2 (307 clips)

| family | clips | frames | minutes | longest clip (min) | labelled frames | boxes | identities | ignore regions | match |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| chirla | 12 | 98,695 | 54.9 | 4.8 | 67,783 | 143,898 | 92 | 0 | iou |
| personpath | 109 | 95,733 | 64.2 | 3.0 | 19,298 | 343,148 | 5,305 | 11,297 | iou |
| hannah | 6 | 65,884 | 45.8 | 10.0 | 51,077 | 78,634 | 144 | 1,798 | iob_gt |
| tbbt | 2 | 61,882 | 43.0 | 22.4 | 58,807 | 103,063 | 14 | 515 | iou |
| sportsmot | 40 | 49,178 | 32.8 | 2.4 | 24,589 | 265,522 | 564 | 0 | iou |
| dancetrack | 35 | 37,180 | 31.0 | 1.8 | 37,180 | 301,266 | 364 | 0 | iou |
| posetrack | 90 | 10,989 | 6.1 | 0.1 | 2,722 | 13,140 | 505 | 0 | iou |
| ava | 2 | 10,792 | 6.0 | 3.0 | 347 | 415 | 117 | 0 | iou |
| mot20h | 4 | 4,464 | 3.0 | 1.1 | 4,464 | 519,033 | 1,240 | 0 | iou |
| mot17h | 7 | 2,657 | 1.5 | 0.3 | 2,657 | 58,255 | 359 | 0 | iou |
| **total** | 307 | 437,454 | 288.2 | | 268,924 | 1,826,374 | 8,704 | 13,610 | |

## val_v2 (41 clips)

| family | clips | frames | minutes | longest clip (min) | labelled frames | boxes | identities | ignore regions | match |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| tbbt | 1 | 31,015 | 21.6 | 21.6 | 29,721 | 48,597 | 23 | 19 | iou |
| chirla | 2 | 15,508 | 8.6 | 4.3 | 13,990 | 39,821 | 16 | 0 | iou |
| hannah | 1 | 14,340 | 10.0 | 10.0 | 10,850 | 21,449 | 68 | 1,359 | iob_gt |
| personpath | 12 | 13,655 | 9.0 | 3.0 | 2,709 | 47,392 | 574 | 1,206 | iou |
| sportsmot | 5 | 7,970 | 5.3 | 1.6 | 3,985 | 47,057 | 75 | 0 | iou |
| dancetrack | 5 | 4,616 | 3.8 | 1.0 | 4,616 | 47,664 | 55 | 0 | iou |
| posetrack | 15 | 1,739 | 1.0 | 0.1 | 460 | 2,134 | 74 | 0 | iou |
| **total** | 41 | 88,843 | 59.3 | | 66,331 | 254,114 | 885 | 2,584 | |

## Labels per family

| family | labels |
|---|---|
| hannah | face / upper-body tracks of the named characters (Technicolor Hannah dataset), sparse: only labelled characters, matched by IoB with the predicted body box |
| tbbt | body boxes of the named characters (VPCD, re-timed to our Blu-ray frames) |
| movienet | cast body boxes on MovieNet keyframes (very sparse: a few frames per shot) |
| dancetrack | full-body boxes of every dancer (official val annotations) |
| pt21 | full-body boxes, PoseTrack21 MOT task (official val; ignore regions) |
| posetrack | PoseTrack18 person boxes (official annotations) |
| sportsmot | full-body boxes, every player |
| mot17h | MOT17 full-body boxes (first half) |
| mot20h | MOT20 full-body boxes (first half) |
| personpath | PersonPath22 full-body boxes |
| chirla | CHIRLA body boxes (multi-camera indoor, persistent identities) |
| ava | AVA v2.2 person boxes (1 fps keyframes) |

## Memory-reader training data (train_v2 + val_v2, 348 clips; from the training log of the released recipe)

Decisions = every labelled detection the PHALP++ memory stage must explain (shot cut, or re-entry after a gap), with every identity seen
before it as a candidate. Keying gt = candidate histories keyed by the ground-truth identity; trk = keyed by the tracker's own ids
(deployment distribution; also the evaluation keying). Synthetic long gaps and virtual cuts are training-only augmentations.

- keying gt: + 8,935 synthetic long-gap decisions (5-60 s)
- keying gt: 75,644 decisions, 1,231,951 candidate pairs (71,253 same-identity, 0 unlabelled)
  - + 73,852 virtual-cut copies
- keying trk: + 12,409 synthetic long-gap decisions (5-60 s)
- keying trk: 43,811 decisions, 1,309,215 candidate pairs (112,164 same-identity, 450,906 unlabelled)
  - + 42,019 virtual-cut copies

Decisions per dataset and situation (keying trk, before augmentation):

| dataset | situation | decisions | with a true candidate | labelled pairs | same-identity pairs |
|---|---|---:|---:|---:|---:|
| ava | cut | 2 | 0 | 6 | 0 |
| ava | reid1-5s | 1 | 0 | 3 | 0 |
| ava | syn_reid5-30s | 41 | 0 | 76 | 0 |
| ava | syn_reid>=30s | 37 | 0 | 60 | 0 |
| chirla | new | 353 | 273 | 6,535 | 975 |
| chirla | reid5-30s | 4 | 4 | 53 | 8 |
| chirla | reid>=30s | 23 | 21 | 600 | 71 |
| chirla | syn_reid5-30s | 413 | 346 | 9,026 | 1,127 |
| chirla | syn_reid>=30s | 299 | 252 | 6,479 | 785 |
| dancetrack | cut | 23 | 19 | 214 | 23 |
| dancetrack | new | 609 | 127 | 2,073 | 171 |
| dancetrack | reid5-30s | 19 | 17 | 197 | 27 |
| dancetrack | reid<1s | 1 | 1 | 3 | 1 |
| dancetrack | reid>=30s | 6 | 5 | 23 | 5 |
| dancetrack | syn_reid5-30s | 1,463 | 1,148 | 17,756 | 1,468 |
| dancetrack | syn_reid>=30s | 663 | 517 | 5,206 | 618 |
| hannah | cut | 66 | 40 | 1,126 | 104 |
| hannah | new | 107 | 51 | 1,445 | 167 |
| hannah | reid1-5s | 2 | 2 | 41 | 5 |
| hannah | reid5-30s | 7 | 6 | 117 | 31 |
| hannah | reid>=30s | 13 | 12 | 241 | 39 |
| hannah | syn_reid5-30s | 595 | 217 | 17,767 | 664 |
| hannah | syn_reid>=30s | 346 | 180 | 11,972 | 575 |
| mot17h | new | 144 | 4 | 597 | 4 |
| mot17h | syn_reid5-30s | 123 | 64 | 2,346 | 66 |
| mot20h | cut | 51 | 46 | 1,896 | 71 |
| mot20h | new | 428 | 46 | 10,297 | 76 |
| mot20h | reid5-30s | 2 | 0 | 75 | 0 |
| mot20h | syn_reid5-30s | 393 | 158 | 28,621 | 186 |
| mot20h | syn_reid>=30s | 43 | 5 | 2,299 | 7 |
| personpath | new | 1,631 | 34 | 3,404 | 38 |
| personpath | reid5-30s | 3 | 1 | 32 | 1 |
| personpath | reid>=30s | 1 | 0 | 28 | 0 |
| personpath | syn_reid5-30s | 4,540 | 482 | 80,480 | 529 |
| personpath | syn_reid>=30s | 855 | 147 | 15,505 | 175 |
| posetrack | cut | 20 | 1 | 87 | 1 |
| posetrack | new | 51 | 9 | 67 | 9 |
| posetrack | reid<1s | 2 | 0 | 16 | 0 |
| posetrack | syn_reid5-30s | 3 | 0 | 0 | 0 |
| sportsmot | cut | 59 | 59 | 764 | 120 |
| sportsmot | new | 1,109 | 447 | 8,376 | 733 |
| sportsmot | reid5-30s | 2 | 2 | 33 | 4 |
| sportsmot | syn_reid5-30s | 1,191 | 765 | 21,595 | 1,199 |
| sportsmot | syn_reid>=30s | 10 | 6 | 157 | 10 |
| tbbt | cut | 1,572 | 1,550 | 53,304 | 30,645 |
| tbbt | new | 19 | 15 | 550 | 268 |
| tbbt | reid1-5s | 5 | 5 | 237 | 193 |
| tbbt | reid5-30s | 18 | 18 | 587 | 387 |
| tbbt | reid<1s | 3 | 3 | 123 | 68 |
| tbbt | reid>=30s | 18 | 18 | 832 | 668 |
| tbbt | syn_reid5-30s | 311 | 266 | 27,214 | 5,642 |
| tbbt | syn_reid>=30s | 1,083 | 930 | 112,811 | 24,415 |
