# Verification of the release against the research code

The release was checked against the research implementation that produced the paper results. The research code
(`sota/run_sota.py` with the final override string) ran first; then this repository's `track.py` with
`configs/phalppp.yaml` ran on the same inputs. All weights were identical: the release cache was assembled with
`python -m scripts.download_weights --from-local <research cache> --link --verify`, and every sha256 matched.

`tests/test_equivalence.py` matches frames by frame index and compares:
- every confirmed track entry: id, box and frames since update;
- the observed ids;
- the shot flags;
- detection scores;
- per-detection face embeddings and CLIP-ReID memory features.

Both runs used the same environment: Python 3.10, torch 2.8.0+cu128, NVIDIA RTX PRO 4000 (Blackwell). Each was the
first 300 frames of the clip (`video.end_frame=300`).

| clip | cuts | frames | track entries | identities | id-mismatch frames | max box deviation | max score / face / appearance deviation | result |
|---|---|---:|---:|---:|---:|---:|---:|---|
| TBBT/VPCD `s01e04_m17` (reference clip) | 75, 213 | 300 / 300 | 525 / 525 | 2 / 2 | 0 | 0.0 px | 0.0 / 0.0 / 0.0 | **identical** |
| TBBT/VPCD `s01e06_m00` | 4, 217, 281 | 300 / 300 | 1111 / 1111 | 8 / 8 | 0 | 0.0 px | 0.0 / 0.0 / 0.0 | **identical** |
| Hannah `bench01_00` | 16, 178 | 300 / 300 | 0 / 0 | 0 / 0 | 0 | - | - | identical (no person tracked in this window) |

Reproduce, given a reference pkl from the research code:

```bash
python tests/test_equivalence.py --reference ref/results/demo_s01e04_m17.pkl \
    --video s01e04_m17.mp4 --end-frame 300 --gpu 0
```

The test runs under pytest when `PHALPPP_REF_PKL` and `PHALPPP_REF_VIDEO` are set (optionally also
`PHALPPP_REF_END_FRAME`).

## What changed relative to the research code

None of the changes below alters the computation of the released configuration; the bit-identical outputs above
confirm this.

**Packaging**
- One package `phalppp`.
- Every hard-coded path replaced by `phalppp/paths.py` (`$PHALPPP_CACHE`, `$PHALPPP_DATA`, `$PHALPPP_WORK`).
- Relative or package imports instead of `sys.path` edits.
- The CLIP-ReID image-encoder file vendored instead of loaded from a checkout.
- InsightFace models read from `$PHALPPP_CACHE/insightface`.

**Removed**
- The experimental SAM 3D Body backend. The released model uses PHALP's HMAR, so the `sam3d.backend=hmar` override is
  no longer needed.
- Its keyframe wrapper.
- The YOLOX MOT-benchmark detectors.
- The KP-RPE user-site path workaround.

All other ablation switches are kept and default to off.

**Optional dependencies**
- detectron2 and 4D-Humans are no longer imported at start-up; detectron2 is needed only for `vitdet_h` and
  ground-truth-box tracking.
- pytube is imported only for YouTube links.

**Torch >= 2.6**
- PHALP's own checkpoints are loaded with `weights_only=False`.
- `track.py` sets `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1` for third-party checkpoints.

**SMPL**
- It is no longer fetched from an unofficial mirror at run time. The user supplies the licensed file once
  (`download_weights.py --smpl`), and it is converted to a chumpy-free pickle. The converted model gives identical
  vertices and joint regressor (max difference 0.0).

**I/O**
- More video and image extensions are accepted.
- New CSV / JSON / box-video exports.

## Other checks

- `pytest`: 61 unit tests of the tracking core pass on CPU without weights.
  - `test_pdist_regression` compares against a reference generated in an older torch/BLAS build. It now uses
    `rtol = 5e-4`, because the float32 pose distance differs by up to 1.2e-4 relative in this environment. That drift
    is identical for the research code in the same environment.
  - The equivalence test is skipped unless its environment variables are set.
- `--help` works for every command-line tool (`track.py`, `scripts/download_weights.py`, `tests/test_equivalence.py`,
  `eval/*`, `training/*`, `baselines/*`). Every module in `eval/`, `training/` and `baselines/` imports cleanly; heavy
  optional dependencies are imported lazily.
- `pip wheel .` builds the `phalppp` package.

## Not verified here

- Benchmark scores on full sequences: only the 300-frame equivalence runs above were executed.
- Retraining the memory reader with `training/`: the commands were syntax- and help-checked, not run.
- The baseline adapters under their own upstream environments: only the Ultralytics ByteTrack adapter ran, on 3 frames
  on CPU.
- Downloads from the public URLs. Weights were linked from an existing cache, and the URLs and Google Drive ids were
  taken from the upstream READMEs. The CLIP ViT-B/16 sha256 matches the hash embedded in its OpenAI URL.
- The PHALP++ weight URLs, which are placeholders until the weights are published.
