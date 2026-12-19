# Benchmark report: bench_pt21 (170/170 clips finished by every row)

IDF1 and ID switches lead; Hannah / TBBT / Titanic use the strict GT-only metrics (sparse labels: named characters only).


## 1. Long-range: strict IDF1 / strict ID switches

| tracker |  |
|---|
| ours |  |
| noarmem |  |
| face |  |
| vanilla |  |
| sam3_gtinit |  |
| memotr |  |
| sambamotr |  |
| motip |  |

## 2. All families: IDF1 / IDs (IDs per 1k frames)

| tracker | pt21 |
|---|---:|
| ours | 0.720 / 716 (35.5) |
| noarmem | 0.705 / 1005 (49.8) |
| face | 0.707 / 777 (38.5) |
| vanilla | 0.690 / 1102 (54.7) |
| sam3_gtinit | 0.850 / 337 (16.7) |
| memotr | 0.699 / 463 (23.0) |
| sambamotr | 0.687 / 512 (25.4) |
| motip | 0.674 / 2152 (106.7) |

## 3. Long-range metrics (Hannah, TBBT, Titanic)

| tracker | family | re-entry >= 5 s | >= 30 s | consistency 30-120 s | fragments / id | purity |
|---|---|---:|---:|---:|---:|---:|

## 4. Every metric per family


### pt21 (170 clips, 20161 frames)

| tracker | IDF1 | IDs | IDs/1k | MOTA | Prec | Recall | FP | FN | HOTA | DetA | AssA | strict IDF1 | strict IDs | strict MOTA |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ours | 0.720 | 716 | 35.5 | 0.455 | 0.835 | 0.736 | 26760 | 45651 | 62.3 | 57.2 | 70.6 | 0.724 | 398 | 0.624 |
| noarmem | 0.705 | 1005 | 49.8 | 0.452 | 0.830 | 0.748 | 27825 | 44411 | 61.3 | 57.8 | 67.9 | 0.691 | 370 | 0.584 |
| face | 0.707 | 777 | 38.5 | 0.452 | 0.834 | 0.733 | 26800 | 45920 | 61.4 | 56.9 | 69.0 | 0.707 | 447 | 0.620 |
| vanilla | 0.690 | 1102 | 54.7 | 0.450 | 0.831 | 0.740 | 27198 | 45298 | 60.5 | 57.2 | 66.8 | 0.694 | 667 | 0.624 |
| sam3_gtinit | 0.850 | 337 | 16.7 | 0.677 | 0.825 | 0.897 | 36526 | 19871 | 70.8 | 66.1 | 77.6 | 0.872 | 94 | 0.773 |
| memotr | 0.699 | 463 | 23.0 | 0.503 | 0.826 | 0.725 | 19892 | 50038 | 58.9 | 53.9 | 66.5 | 0.691 | 198 | 0.593 |
| sambamotr | 0.687 | 512 | 25.4 | 0.516 | 0.841 | 0.701 | 16992 | 50406 | 57.9 | 53.8 | 64.7 | 0.664 | 226 | 0.549 |
| motip | 0.674 | 2152 | 106.7 | 0.404 | 0.791 | 0.763 | 30426 | 42026 | 56.8 | 54.6 | 61.3 | 0.656 | 544 | 0.535 |
