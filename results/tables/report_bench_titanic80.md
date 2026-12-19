# Benchmark report: bench_titanic80 (80/80 clips finished by every row)

IDF1 and ID switches lead; Hannah / TBBT / Titanic use the strict GT-only metrics (sparse labels: named characters only).


## 1. Long-range: strict IDF1 / strict ID switches

| tracker | movienet IDF1 | movienet IDs |
|---|---:|---:|
| ours | 0.285 | 159 |
| noarmem | 0.206 | 531 |
| face | 0.018 | 1 |
| vanilla | 0.013 | 1 |
| sam3_gtinit | 0.397 | 83 |
| memotr | 0.071 | 16 |
| sambamotr | 0.078 | 29 |
| motip | 0.041 | 15 |

## 2. All families: IDF1 / IDs (IDs per 1k frames)

| tracker | movienet |
|---|---:|
| ours | 0.245 / 1562 (2.9) |
| noarmem | 0.201 / 2531 (4.7) |
| face | 0.106 / 2548 (4.8) |
| vanilla | 0.101 / 2898 (5.4) |
| sam3_gtinit | 0.404 / 430 (0.8) |
| memotr | 0.132 / 1674 (3.1) |
| sambamotr | 0.149 / 1446 (2.7) |
| motip | 0.149 / 1489 (2.8) |

## 3. Long-range metrics (Hannah, TBBT, Titanic)

| tracker | family | re-entry >= 5 s | >= 30 s | consistency 30-120 s | fragments / id | purity |
|---|---|---:|---:|---:|---:|---:|
| ours | movienet | 0.398 | 0.104 | 0.187 | 7.45 | 0.927 |
| noarmem | movienet | 0.260 | 0.138 | 0.128 | 8.44 | 0.843 |
| face | movienet | 0.093 | 0.000 | 0.002 | 14.95 | - |
| vanilla | movienet | 0.084 | 0.000 | 0.002 | 16.84 | - |
| sam3_gtinit | movienet | 0.556 | 0.407 | 0.516 | 2.47 | 0.710 |
| memotr | movienet | 0.188 | 0.005 | 0.014 | 10.28 | 0.845 |
| sambamotr | movienet | 0.230 | 0.004 | 0.038 | 8.51 | 0.628 |
| motip | movienet | 0.298 | 0.000 | 0.047 | 8.44 | 0.551 |

## 4. Every metric per family


### movienet (80 clips, 534196 frames)

| tracker | IDF1 | IDs | IDs/1k | MOTA | Prec | Recall | FP | FN | HOTA | DetA | AssA | strict IDF1 | strict IDs | strict MOTA |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ours | 0.245 | 1562 | 2.9 | -0.558 | 0.485 | 0.764 | 4044 | 922 | 0.5 | 0.4 | 0.9 | 0.285 | 159 | 0.267 |
| noarmem | 0.201 | 2531 | 4.7 | -0.832 | 0.471 | 0.824 | 4609 | 651 | 0.4 | 0.3 | 0.6 | 0.206 | 531 | 0.140 |
| face | 0.106 | 2548 | 4.8 | -0.818 | 0.470 | 0.731 | 4144 | 1086 | 0.5 | 0.3 | 1.0 | 0.018 | 1 | 0.010 |
| vanilla | 0.101 | 2898 | 5.4 | -0.874 | 0.475 | 0.793 | 4319 | 789 | 0.6 | 0.3 | 1.1 | 0.013 | 1 | 0.007 |
| sam3_gtinit | 0.404 | 430 | 0.8 | -0.528 | 0.438 | 0.676 | 4970 | 1395 | 0.4 | 0.4 | 0.4 | 0.397 | 83 | 0.175 |
| memotr | 0.132 | 1674 | 3.1 | -0.596 | 0.415 | 0.597 | 3388 | 1572 | 0.4 | 0.3 | 0.7 | 0.071 | 16 | 0.049 |
| sambamotr | 0.149 | 1446 | 2.7 | -0.400 | 0.463 | 0.572 | 2731 | 1659 | 0.4 | 0.3 | 0.6 | 0.078 | 29 | 0.053 |
| motip | 0.149 | 1489 | 2.8 | -0.406 | 0.487 | 0.605 | 2738 | 1555 | 0.4 | 0.3 | 0.6 | 0.041 | 15 | 0.027 |
