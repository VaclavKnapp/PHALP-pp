# Hyperparameter sensitivity: six 2-minute TBBT windows, one hyperparameter of the released configuration moved at a time

Strict IDF1 / MOTA: means over the clips; ID switches: total (strict); HOTA / AssA / DetA: TrackEval on all predictions, means over the clips.

| parameter | paper | value | strict IDF1 | change | strict MOTA | ID switches | HOTA | AssA | DetA | clips better / worse |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| released configuration | | | 82.7 | | 94.8 | 64 | 59.7 | 60.7 | 60.0 | |
| tau_p: reader probability to accept a link | 0.30 | 0.20 | 82.3 | -0.5 | 92.4 | 61 | 59.6 | 60.6 | 60.0 | 0 / 2 |
| tau_p: reader probability to accept a link | 0.30 | 0.40 | 80.7 | -2.0 | 94.9 | 68 | 59.0 | 59.5 | 60.0 | 1 / 2 |
| tau_f: face threshold at a boundary, at re-identification | 0.30, 0.40 | 0.25, 0.35 | 82.7 | +0.0 | 94.5 | 64 | 59.7 | 60.7 | 60.0 | 0 / 0 |
| tau_f: face threshold at a boundary, at re-identification | 0.30, 0.40 | 0.35, 0.45 | 82.7 | -0.1 | 94.9 | 66 | 59.7 | 60.7 | 60.0 | 0 / 1 |
| beta_F: face factor weight | 4 | 2 | 82.3 | -0.4 | 95.4 | 62 | 60.0 | 61.1 | 60.0 | 0 / 1 |
| beta_F: face factor weight | 4 | 8 | 82.8 | +0.0 | 95.9 | 58 | 60.2 | 61.8 | 60.0 | 1 / 1 |
| tau_y: young-track absorption threshold | 0.45 | 0.40 | 82.7 | +0.0 | 94.8 | 64 | 59.7 | 60.7 | 60.0 | 0 / 0 |
| tau_y: young-track absorption threshold | 0.45 | 0.50 | 82.1 | -0.7 | 94.8 | 64 | 59.5 | 60.3 | 60.0 | 0 / 3 |
| tau_a: appearance threshold (boundary, no usable face) | 0.50 | 0.40 | 82.2 | -0.5 | 91.5 | 60 | 59.0 | 59.4 | 60.0 | 0 / 1 |
| tau_a: appearance threshold (boundary, no usable face) | 0.50 | 0.60 | 82.2 | -0.5 | 95.6 | 65 | 59.6 | 60.7 | 60.0 | 1 / 2 |
| delta_x: exclusive admission margin | 0.15 | 0.10 | 82.7 | +0.0 | 94.8 | 64 | 59.7 | 60.7 | 60.0 | 0 / 0 |
| delta_x: exclusive admission margin | 0.15 | 0.20 | 82.7 | +0.0 | 94.8 | 64 | 59.7 | 60.7 | 60.0 | 0 / 0 |
| TransNetV2 boundary probability | 0.3 | 0.2 | 82.7 | +0.0 | 94.8 | 64 | 59.7 | 60.7 | 60.0 | 0 / 0 |
| TransNetV2 boundary probability | 0.3 | 0.5 | 82.7 | +0.0 | 94.8 | 64 | 59.7 | 60.7 | 60.0 | 0 / 0 |
| T_lost: frames unseen before retirement | 200 | 100 | 80.8 | -2.0 | 92.3 | 61 | 58.7 | 58.5 | 59.9 | 1 / 4 |
| T_lost: frames unseen before retirement | 200 | 400 | 82.5 | -0.2 | 94.9 | 65 | 59.6 | 60.4 | 60.0 | 1 / 1 |
