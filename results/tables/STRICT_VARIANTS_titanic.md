# Titanic strict IDF1, three aggregation rules (80 clips with results)

A = mean per-clip strict IDF1 (all clips); B = mean per-clip over clips with >= 50 labelled boxes; C = pooled strict IDF1 (IDTP/IDFP/IDFN summed over all clips). n = clips per row.


## bench01 (37 clips, 0 with >= 50 boxes; 37 common to all rows)

| row | n | A all | B >=50 boxes (n) | C pooled | common: A / B / C |
|---|---:|---:|---:|---:|---|
| ours | 37 | 0.220 | nan (0) | 0.306 | 0.220 / - / 0.306 |
| noarmem | 37 | 0.132 | nan (0) | 0.187 | 0.132 / - / 0.187 |
| face | 37 | 0.000 | nan (0) | 0.000 | 0.000 / - / 0.000 |
| vanilla | 37 | 0.000 | nan (0) | 0.000 | 0.000 / - / 0.000 |
| memotr | 37 | 0.057 | nan (0) | 0.069 | 0.057 / - / 0.069 |
| sambamotr | 37 | 0.039 | nan (0) | 0.059 | 0.039 / - / 0.059 |
| motip | 37 | 0.050 | nan (0) | 0.068 | 0.050 / - / 0.068 |
| sam3_gtinit | 37 | 0.338 | nan (0) | 0.465 | 0.338 / - / 0.465 |

## bench05 (30 clips, 18 with >= 50 boxes; 30 common to all rows)

| row | n | A all | B >=50 boxes (n) | C pooled | common: A / B / C |
|---|---:|---:|---:|---:|---|
| ours | 30 | 0.316 | 0.414 (18) | 0.401 | 0.316 / 0.414 / 0.401 |
| noarmem | 30 | 0.220 | 0.317 (18) | 0.299 | 0.220 / 0.317 / 0.299 |
| face | 30 | 0.010 | 0.016 (18) | 0.013 | 0.010 / 0.016 / 0.013 |
| vanilla | 30 | 0.015 | 0.024 (18) | 0.021 | 0.015 / 0.024 / 0.021 |
| memotr | 30 | 0.071 | 0.118 (18) | 0.108 | 0.071 / 0.118 / 0.108 |
| sambamotr | 30 | 0.082 | 0.136 (18) | 0.128 | 0.082 / 0.136 / 0.128 |
| motip | 30 | 0.046 | 0.076 (18) | 0.076 | 0.046 / 0.076 / 0.076 |
| sam3_gtinit | 30 | 0.404 | 0.463 (18) | 0.496 | 0.404 / 0.463 / 0.496 |

## bench10 (10 clips, 8 with >= 50 boxes; 10 common to all rows)

| row | n | A all | B >=50 boxes (n) | C pooled | common: A / B / C |
|---|---:|---:|---:|---:|---|
| ours | 10 | 0.303 | 0.297 (8) | 0.340 | 0.303 / 0.297 / 0.340 |
| noarmem | 10 | 0.228 | 0.215 (8) | 0.250 | 0.228 / 0.215 / 0.250 |
| face | 10 | 0.023 | 0.029 (8) | 0.027 | 0.023 / 0.029 / 0.027 |
| vanilla | 10 | 0.026 | 0.032 (8) | 0.030 | 0.026 / 0.032 / 0.030 |
| memotr | 10 | 0.084 | 0.104 (8) | 0.124 | 0.084 / 0.104 / 0.124 |
| sambamotr | 10 | 0.085 | 0.106 (8) | 0.124 | 0.085 / 0.106 / 0.124 |
| motip | 10 | 0.030 | 0.037 (8) | 0.048 | 0.030 / 0.037 / 0.048 |
| sam3_gtinit | 10 | 0.367 | 0.362 (8) | 0.441 | 0.367 / 0.362 / 0.441 |

## bench30 (3 clips, 3 with >= 50 boxes; 3 common to all rows)

| row | n | A all | B >=50 boxes (n) | C pooled | common: A / B / C |
|---|---:|---:|---:|---:|---|
| ours | 3 | 0.220 | 0.220 (3) | 0.239 | 0.220 / 0.220 / 0.239 |
| noarmem | 3 | 0.176 | 0.176 (3) | 0.187 | 0.176 / 0.176 / 0.187 |
| face | 3 | 0.033 | 0.033 (3) | 0.031 | 0.033 / 0.033 / 0.031 |
| vanilla | 3 | 0.000 | 0.000 (3) | 0.000 | 0.000 / 0.000 / 0.000 |
| memotr | 3 | 0.060 | 0.060 (3) | 0.061 | 0.060 / 0.060 / 0.061 |
| sambamotr | 3 | 0.074 | 0.074 (3) | 0.078 | 0.074 / 0.074 / 0.078 |
| motip | 3 | 0.038 | 0.038 (3) | 0.042 | 0.038 / 0.038 / 0.042 |
| sam3_gtinit | 3 | 0.417 | 0.417 (3) | 0.411 | 0.417 / 0.417 / 0.411 |

## labelled boxes per clip

bench01_005 9, bench01_009 8, bench01_012 17, bench01_016 11, bench01_021 6, bench01_029 7, bench01_032 24, bench01_037 19, bench01_040 19, bench01_046 11, bench01_049 25, bench01_053 23, bench01_056 22, bench01_060 27, bench01_063 11, bench01_067 15, bench01_070 12, bench01_075 16, bench01_079 9, bench01_084 19, bench01_089 30, bench01_092 6, bench01_102 29, bench01_106 5, bench01_111 20, bench01_114 22, bench01_118 10, bench01_121 25, bench01_130 15, bench01_133 20, bench01_137 22, bench01_140 19, bench01_144 14, bench01_150 7, bench01_157 20, bench01_163 9, bench01_173 7, bench05_00 13, bench05_01 34, bench05_02 54, bench05_04 40, bench05_05 20, bench05_06 75, bench05_07 85, bench05_09 86, bench05_10 94, bench05_11 106, bench05_12 117, bench05_14 72, bench05_15 60, bench05_16 57, bench05_17 71, bench05_19 14, bench05_20 82, bench05_21 59, bench05_22 60, bench05_24 74, bench05_25 36, bench05_26 85, bench05_27 97, bench05_29 30, bench05_30 28, bench05_31 20, bench05_32 75, bench05_34 13, bench05_35 11, bench05_36 12, bench10_00 47, bench10_02 59, bench10_04 183, bench10_06 203, bench10_08 121, bench10_10 136, bench10_12 116, bench10_14 128, bench10_16 111, bench10_18 12, bench30_00 358, bench30_01 298, bench30_02 291
