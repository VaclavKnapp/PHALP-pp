# Benchmark report: abl_tbbt (34/34 clips finished by every row)

IDF1 and ID switches lead; Hannah / TBBT use the strict GT-only metrics (sparse labels: named characters only).


## 1. Long-range: strict IDF1 / strict ID switches

| tracker | tbbt IDF1 | tbbt IDs |
|---|---:|---:|
| abl_noappe3d | 0.682 | 895 |
| abl_nopose | 0.702 | 804 |
| abl_noloc | 0.677 | 1086 |
| abl_nonear | 0.708 | 733 |
| abl_memnoface | 0.362 | 1367 |
| abl_memnoappe | 0.619 | 1704 |

## 2. All families: IDF1 / IDs (IDs per 1k frames)

| tracker | tbbt |
|---|---:|
| abl_noappe3d | 0.539 / 1421 (7.4) |
| abl_nopose | 0.555 / 1210 (6.3) |
| abl_noloc | 0.539 / 1774 (9.3) |
| abl_nonear | 0.559 / 1123 (5.9) |
| abl_memnoface | 0.284 / 1778 (9.3) |
| abl_memnoappe | 0.490 / 1998 (10.5) |

## 3. Long-range metrics (Hannah, TBBT)

| tracker | family | re-entry >= 5 s | >= 30 s | across cuts | consistency 30-120 s | fragments / id | purity |
|---|---|---:|---:|---:|---:|---:|---:|
| abl_noappe3d | tbbt | 0.662 | 0.301 | 0.918 | 0.628 | 2.98 | 0.966 |
| abl_nopose | tbbt | 0.658 | 0.372 | 0.919 | 0.644 | 2.74 | 0.973 |
| abl_noloc | tbbt | 0.654 | 0.316 | 0.913 | 0.570 | 3.33 | 0.974 |
| abl_nonear | tbbt | 0.688 | 0.389 | 0.921 | 0.644 | 2.65 | 0.978 |
| abl_memnoface | tbbt | 0.291 | 0.000 | 0.837 | 0.082 | 5.10 | 0.973 |
| abl_memnoappe | tbbt | 0.599 | 0.372 | 0.795 | 0.536 | 4.16 | 0.987 |

## 4. Every metric per family


### tbbt (34 clips, 190911 frames)

| tracker | IDF1 | IDs | IDs/1k | MOTA | Prec | Recall | FP | FN | HOTA | DetA | AssA | strict IDF1 | strict IDs | strict MOTA |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| abl_noappe3d | 0.539 | 1421 | 7.4 | 0.310 | 0.640 | 0.974 | 231871 | 9051 | 54.5 | 57.2 | 53.0 | 0.682 | 895 | 0.888 |
| abl_nopose | 0.555 | 1210 | 6.3 | 0.312 | 0.640 | 0.974 | 231229 | 9120 | 55.4 | 57.3 | 54.7 | 0.702 | 804 | 0.891 |
| abl_noloc | 0.539 | 1774 | 9.3 | 0.298 | 0.636 | 0.974 | 236062 | 9001 | 54.1 | 57.1 | 51.8 | 0.677 | 1086 | 0.898 |
| abl_nonear | 0.559 | 1123 | 5.9 | 0.319 | 0.642 | 0.973 | 228812 | 9310 | 55.6 | 57.5 | 55.0 | 0.708 | 733 | 0.895 |
| abl_memnoface | 0.284 | 1778 | 9.3 | 0.320 | 0.643 | 0.972 | 227161 | 9781 | 39.4 | 57.6 | 28.3 | 0.362 | 1367 | 0.888 |
| abl_memnoappe | 0.490 | 1998 | 10.5 | 0.319 | 0.643 | 0.972 | 227233 | 9596 | 52.1 | 57.5 | 48.9 | 0.619 | 1704 | 0.919 |
