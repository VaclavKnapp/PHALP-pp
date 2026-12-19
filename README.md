# PHALP++: Remembering Faces for Long-Range Human Tracking

[Project page](https://phalp-plus-plus.github.io) | [Paper](https://arxiv.org/pdf/2612.04681) | [arXiv](https://arxiv.org/abs/2612.04681)

Václav Knapp, Neerja Thakkar, Jitendra Malik

PHALP++ tracks every person in a video and keeps their identity when they leave and come back: across occlusions,
camera cuts and minutes-long absences, as in films, TV series and other edited footage. It extends the 3-D tracker
[PHALP](https://github.com/brjathu/PHALP) (Rajasegaran et al., CVPR 2022) with:

1. **Face identity as an extra association cue.** Faces are detected inside each body box, assigned to a body only when
   the geometry agrees, and embedded with AdaFace. Detections without a usable face still work.
2. **A quality-aware memory per track.** Each identity stores its best faces (up to 30) and recent body-appearance
   features (CLIP-ReID, up to 20). The memory is not overwritten when the person is out of view.
3. **Shot-aware association.** Shots are found with TransNetV2. Within a shot, PHALP's 3-D appearance, pose and location
   cost is used. At a cut, identities are matched by their memories: a rule on face and appearance similarity decides
   which links are admissible.
   Every frame, lost and retired identities can be re-identified, and young fragments can be merged back into an older
   identity.
4. **A learned memory reader.** A small attention model (about 90k parameters) reads a candidate's whole memory bank and
   ranks the candidates that PHALP++'s rule admits at cuts and at re-identification.

The pipeline runs online and frame by frame. The one exception is TransNetV2, which scores shot boundaries in a first
pass over the frames.

An optional **offline mode** (`tracking_mode=offline`) adds one step after tracking: the finished tracks are clustered
on their faces and appearance, which merges identities that the online tracker split. See [Offline mode](#offline-mode).

| stage | released configuration (`configs/phalppp.yaml`) |
|---|---|
| person detection | YOLO11x-seg @1024, score >= 0.3, containment NMS 0.8, boxes down to 24 x 48 px |
| shot boundaries | TransNetV2, threshold 0.3 |
| 3-D person | PHALP's HMAR (SMPL pose, camera, UV-texture appearance) and its pose / location predictors |
| faces | InsightFace antelopev2 detection + landmarks, AdaFace IR-101 (WebFace12M) embeddings, head-zone gate 0.45, exclusive admission margin 0.15 |
| body appearance in memory | CLIP-ReID ViT-B/16 (SIE + OLP, MSMT17) |
| association | PHALP cost within a shot, memory matching at cuts and at re-identification, track-aware initialisation (IoU 0.5), memory reader in rank mode (p >= 0.30) |

## Installation

Tested with Python 3.10, PyTorch 2.8 (CUDA 12.8) on Linux with an NVIDIA GPU.

```bash
git clone https://github.com/VaclavKnapp/PHALP-pp.git PHALPpp && cd PHALPpp
python -m venv .venv && source .venv/bin/activate
pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128   # pick your CUDA build
pip install -r requirements.txt
pip uninstall -y onnxruntime onnxruntime-gpu && pip install onnxruntime-gpu==1.23.2   # GPU machines, see below
pip install -e .            # optional: makes `phalppp` importable from anywhere
```

`requirements.txt` pins the exact versions used for the paper results.

**ONNX Runtime on the GPU:** `insightface` depends on the CPU package `onnxruntime`, which is installed next to
`onnxruntime-gpu` and replaces its files, so face detection would silently run on the CPU. The `pip uninstall ... && pip
install onnxruntime-gpu` line above leaves only the GPU build. The tracker logs the provider in use
(`StrictFaceExtractor ready (... providers=CUDAExecutionProvider ...)`) and warns when it is not the GPU. On a CPU-only
machine skip that line and install `onnxruntime==1.23.2` instead of `onnxruntime-gpu`.

**detectron2** is optional: it is needed only for `detector.name=vitdet_h` (PHALP's original detector). The install
command is in the comments of `requirements.txt`.

**PyTorch >= 2.6 note:** `torch.load` defaults to `weights_only=True`, which rejects some third-party checkpoints. The
release handles this itself: PHALP's HMAR and pose-predictor checkpoints are loaded with `weights_only=False`, and
`track.py` / `phalppp.run` set `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1` for the Ultralytics checkpoint. You do not need to set
anything. Only load checkpoints from the sources listed below.

## Model weights

All weights live in one folder, `$PHALPPP_CACHE` (default `~/.cache/phalppp`). None of them is stored in git.

```bash
python -m scripts.download_weights                      # downloads everything that is freely downloadable
python -m scripts.download_weights --smpl /path/to/basicmodel_neutral_lbs_10_207_0_v1.1.0.pkl
python -m scripts.download_weights --check              # what is still missing
python -m scripts.download_weights --verify             # compare sha256 with the files used for the paper
```

(`python scripts/download_weights.py ...` works the same after `pip install -e .`.)

| file(s) | source |
|---|---|
| PHALP / HMAR checkpoints and 3-D assets | PHALP's own download server (automatic) |
| **SMPL neutral model** | **licence-gated**: register at <https://smpl.is.tue.mpg.de>, download "SMPL for Python" (version 1.1.0) and pass the neutral `.pkl` with `--smpl`. It is converted once to a plain pickle (`chumpy` is not needed). |
| YOLO11x-seg | Ultralytics GitHub release (automatic) |
| InsightFace antelopev2 | InsightFace GitHub release (automatic) |
| AdaFace IR-101 | Hugging Face `minchul/cvlface_adaface_ir101_webface12m` (automatic) |
| CLIP ViT-B/16 | OpenAI (automatic) |
| CLIP-ReID ViT-B/16 SIE+OLP MSMT17 | the CLIP-ReID authors' Google Drive (automatic with `gdown`; otherwise the script prints the link) |
| **PHALP++ memory reader** `bank_attn.pt` + `appe_pca_clipreid.npz` | the [project page](https://phalp-plus-plus.github.io) (automatic) |

`--from-local DIR [--link]` copies or symlinks files from an existing folder laid out like the cache instead of
downloading them; an SMPL model found there (for example in a PHALP cache) is converted in the same way as with `--smpl`. TransNetV2 weights come with the `transnetv2-pytorch` package.

## Usage

```bash
python track.py --video path/to/video.mp4
```

```bash
python track.py --video path/to/frames/ --output out/ --render --device cuda:0
python track.py --video clip.mp4 --config configs/phalppp.yaml video.end_frame=300 detector.imgsz=1280
```

- `--video` takes a video file (`.mp4 .avi .mov .mkv .webm .m4v`) or a folder of `.jpg` / `.png` frames, sorted by name.
- `--config` defaults to the released model.
- `--output` defaults to `outputs/<video name>`.
- Trailing `key=value` arguments override any config field. The fields are listed in `configs/phalppp.yaml`,
  `phalppp/tracker/config.py` and `phalppp/phalp/configs/base.py`.

Python API:

```python
from phalppp.run import load_config, run_tracker
from phalppp import export
cfg = load_config("configs/phalppp.yaml", ["video.source=clip.mp4", "video.output_dir=out"])
rows = export.load_tracks(run_tracker(cfg))     # [{"frame", "track_id", "x", "y", "w", "h", "conf", "shot_cut"}, ...]
```

### Offline mode

```bash
python track.py --video film.mp4 tracking_mode=offline                     # track, then merge split identities
python -m phalppp.offline out/results/demo_film.pkl clustered.pkl          # the same step on an existing online result
```

The online tracker cannot go back: a person who is not recognised when they return keeps a second identity. On long
edited video this is its main error. Once the video has ended, every track has all of its faces, and the split
identities can be merged. `tracking_mode=offline` runs the online tracker unchanged and then clusters its tracks
(`phalppp/offline.py`). No model is run again; the step takes seconds and reads only the results file.

1. Each track with a usable face is described by the quality-weighted mean of its AdaFace embeddings. The two most
   similar clusters are merged until no pair reaches a cosine of `offline.tau` (0.30).
2. Two tracks seen as two separate boxes in more than `offline.co_frames` (20) frames are two people and are not
   merged. The exception is a pair with nearly identical mean faces (`offline.hi`, 0.6) and a short overlap.
3. A track without a usable face joins a face cluster when a track of that cluster, close in time, has the same
   CLIP-ReID appearance (`offline.a_tau`, 0.8). `offline.appearance=false` turns this stage off.

Tracks are never split and boxes do not change. A merged identity takes the smallest id of its tracks. All options are
in `OfflineConfig` (`phalppp/tracker/config.py`); the defaults were chosen on clips outside the benchmarks.

The appearance stage needs the CLIP-ReID memory features of the released configuration and the reader's PCA basis
(`appe_pca_clipreid.npz`); without them only faces are used, and a log line says so. The results file is written a
second time after clustering. `track.py --render` draws the merged ids; PHALP's own mesh renderer (`render.enable=true`)
draws while tracking and shows the online ids.

Strict IDF1 on the paper's benchmarks, online -> offline (full tables in
[`results/tables/offline_mode.md`](results/tables/offline_mode.md)):

| TBBT | Hannah | Titanic | DanceTrack | PoseTrack21 |
|---|---|---|---|---|
| 77.8 -> 93.2 | 78.2 -> 90.3 | 36.1 -> 64.3 | 59.6 -> 62.9 | 72.4 -> 71.4 |

Use it for long edited video with visible faces. On PoseTrack21 (clips of a few seconds, small faces) it is slightly
worse than the online tracker. It also makes mistakes of its own: on TBBT, 31 of the 222 merged identities contain
tracks of two different labelled people. The numbers in the paper's main tables are from the online tracker.

### Outputs

Written to the output folder:

| file | content |
|---|---|
| `tracks.csv` | one row per observed box: `frame, track_id, x, y, w, h, conf, shot_cut` (0-based frame index, pixel box `[x, y, w, h]`) |
| `tracks.json` | the same rows grouped per frame: `[{"frame", "shot_cut", "tracks": [{"id", "bbox_xywh", "conf"}]}]` |
| `results/demo_<name>.pkl` | the full PHALP-format result (joblib), described below |
| `tracks.mp4` | with `--render`: the frames with boxes and track ids drawn on them |
| `_DEMO/<name>/img/` | the extracted frames; you can delete them |
| `results/demo_<name>_offline.json` | offline mode only: number of tracks and identities, the options used, and `identity_of` (online id -> merged id, for every track that was merged) |
| `results/demo_<name>_online.pkl` | offline mode with `offline.keep_online=true`: the result of the online run before clustering |

The `.pkl` maps every frame to a record with these fields:
- `time`: frame index.
- `shot`: 1 on the first frame of a new shot.
- `tid`, `bbox`, `tracked_time`: every confirmed track, with the frames since it was last observed (`0` = observed in
  this frame).
- `tracked_ids`, `tracked_bbox`: the observed tracks only.
- per-track lists `conf`, `smpl`, `camera`, `3d_joints`, `2d_joints`, `mask` (COCO RLE) and `extra_data`. `extra_data`
  holds the face box, embedding and quality, and the CLIP-ReID memory feature `appe_mem`.

Ids are positive integers and stay the same for a person across the whole video. When PHALP++ later recognises a young
track as an older identity, the frames already written are relabelled before the file is saved.

In offline mode all files hold the merged ids. Each record of the `.pkl` also has `online_tid`, the ids of the online
run in the order of `tid`. If two merged tracks are in the same frame, one entry is kept (the observed one; of two
observed tracks, the one seen in more frames).

Speed depends on the number of people and faces in view. For reference, a 1138 x 640 TV clip with one or two people ran
at about 2.8 frames per second on a shared NVIDIA RTX PRO 4000 (Blackwell). That figure includes the one-off
TransNetV2 pass but not model loading.

## Evaluation, training and baselines

- **`eval/`** covers benchmark evaluation. It holds:
  - dataset preparation for Hannah, TBBT/VPCD, MovieNet/Titanic, PoseTrack18/21, DanceTrack, SportsMOT, MOT17/20,
    PersonPath22, CHIRLA and AVA;
  - the paper's splits (`eval/splits.json`: `train_v2`, `val_v2`, `bench_paper`, `bench_titanic80`, `bench_pt21`);
  - a multi-GPU benchmark runner (`python -m eval.run_benchmark`);
  - the metrics: strict GT-only IDF1, HOTA/AssA/IDF1 through TrackEval, and long-range metrics (re-entry recall,
    identity consistency vs gap).

  See `eval/README.md`.
- **`training/`** is the memory-reader pipeline used for the released checkpoint:
  1. collection runs of the non-learned tracker;
  2. identity-labelled observation streams;
  3. CLIP-ReID features and the appearance PCA;
  4. `train_armem.py` (bank-attention reader, decision-level cross-entropy, synthetic long gaps, train_v2 + val_v2).

  See `training/README.md`.
- **`baselines/`** has adapters that run the compared trackers under one input/output contract:
  - Ultralytics ByteTrack / BoT-SORT / OC-SORT / TrackTrack
  - BoostTrack++, MOTIP, CAMELTrack, SambaMOTR, MeMOTR, TrackFormer
  - SAM 2.1 / SAM 3 ground-truth-initialised references
  - a face-only control

  Setup and licences are in `baselines/README.md`.

Ablation switches used in the paper stay in the configuration but are off in the released model:
- `memx.*`: alternative memory designs;
- `assoc.learned_model`: learned pairwise scorer;
- `assoc.rescue_*`: 2-D rescue pass;
- `armem.model=null`: PHALP++ without the memory reader (the paper's "w/o reader" row). The hand-set memory cost then
  decides alone, with a ratio test against the runner-up candidate at cuts (`assoc.cut_margin`);
- `appearance.name=hmar`: PHALP's texture code instead of CLIP-ReID in the memory;
- `phalp.mode=vanilla|face`: base PHALP, or PHALP plus faces.

## Repository layout

```
track.py                  one-command inference
configs/phalppp.yaml      the released configuration
phalppp/                  the package
  paths.py                every on-disk location ($PHALPPP_CACHE, $PHALPPP_DATA, $PHALPPP_WORK)
  run.py, export.py       config loading / tracking entry point, CSV / JSON / video export
  offline.py              offline mode: clustering of the finished tracks (tracking_mode=offline)
  tracker/                PHALP++ components: detectors, shots, faces, CLIP-ReID memory appearance, association extensions
  armem/                  learned memory reader (model, token builder, online scorer)
  phalp/                  vendored PHALP base (HMAR, predictors, DeepSORT-style tracker, PHALP++ memory bank and face cue)
  third_party/            vendored CLIP-ReID image-encoder code (MIT)
scripts/download_weights.py
eval/  training/  baselines/
```

## Licences

The code in this repository is MIT (`LICENSE`). The vendored PHALP code keeps its MIT notice
(Copyright (c) 2022 University of California, Berkeley). The models PHALP++ needs come with their own terms, listed in
**`THIRD_PARTY_NOTICES.md`**. In short:
- **Ultralytics YOLO11 is AGPL-3.0.**
- The **InsightFace antelopev2** models, **AdaFace** (WebFace data), **CLIP-ReID** (MSMT17 data), **SMPL** and the
  `smplx` package are for **non-commercial research** only.
- `phalppp/phalp/external/deep_sort_/` derives from deep_sort, which is GPL-3.0 upstream.

Commercial use needs replacements or separate licences for these components.

## Citation

```bibtex
@misc{knapp2026rememberingfaceslongrangehuman,
      title={Remembering Faces for Long-Range Human Tracking}, 
      author={Václav Knapp and Neerja Thakkar and Jitendra Malik},
      year={2026},
      eprint={2612.04681},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2612.04681}, 
}
```

Please also cite the components you use: CLIP-ReID, AdaFace, InsightFace (SCRFD), TransNetV2, YOLO11 and SMPL.

## Results

The paper's tables, per-clip metrics, dataset statistics and the memory reader's held-out evaluation are in [`results/`](results/README.md).

The tracker is deterministic on one machine, but outputs are bit-identical only on the same GPU model and library
versions. On another GPU, floating-point differences of the networks can flip a single association decision, which moves
the score of an individual clip by a few points in either direction.
