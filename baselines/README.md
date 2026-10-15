# Baselines

Adapters that run published trackers on the paper benchmarks under **one input / output contract**, so every row is scored by
the same evaluator (`eval/`) on the same clips and frame windows as PHALP++. Nothing here is tuned on the benchmark clips: each
adapter uses a published checkpoint and the upstream default hyper-parameters (listed in each adapter's docstring).

| runner | adapter | tracker | detector | environment |
|---|---|---|---|---|
| `bytetrack`, `botsort`, `botsort_reid`, `ocsort`, `deepocsort`, `tracktrack` | `run_ultra_tracker.py --tracker <runner>` | Ultralytics trackers | YOLO11x-seg (same as PHALP++) | PHALP++ env |
| `faceid` | `run_faceid.py` | face-recognition-only identity clustering | YOLO11x-seg + PHALP++ face stack | PHALP++ env |
| `boosttrack` | `run_boosttrack.py` | BoostTrack++ (BoxMOT) | YOLO11x-seg | own env |
| `motip` | `run_motip.py` | MOTIP | end-to-end | own env |
| `cameltrack` | `run_cameltrack.py` | CAMELTrack (TrackLab) | YOLO11x-seg + RTMPose | own env |
| `sambamotr` | `run_sambamotr.py` | SambaMOTR | end-to-end | own env |
| `memotr` | `run_memotr.py` | MeMOTR | end-to-end | own env |
| `trackformer` | `run_trackformer.py` | TrackFormer | end-to-end | own env |
| `sam21_gtinit`, `sam3_gtinit` | `run_sam21_gtinit.py`, `run_sam3_gtinit.py` | SAM 2.1 / SAM 3 video segmentation, **ground-truth initialised** (reference rows, not comparable trackers) | GT box prompts | SAM env |

The paper's short-range rows are TrackTrack and BoostTrack++ (ByteTrack, BoT-SORT + ReID and OC-SORT for reference), the
long-range rows MOTIP, CAMELTrack, SambaMOTR, MeMOTR and TrackFormer; FaceID is the face-only control; the SAM rows are
oracle-initialised references.

## Adapter contract

Run from the repository root:

    python -m baselines.<adapter> --source <video file | image folder> --out <run dir> --start-frame <s> --end-frame <e> [tracker flags]

* `--start-frame s` (default 0) / `--end-frame e` (default -1 = to the end): only frames with 0-based index `s <= i < e` are
  processed (half-sequence clips such as MOT17 `__h2` start in the middle of the image folder).
* One GPU, given by `CUDA_VISIBLE_DEVICES`.
* Output: `<out>/results/demo_<name>.pkl` (joblib), `<name>` = basename of `--source` without extension:

      { frame_key: {"tracked_ids": [int, ...], "tracked_bbox": [[x, y, w, h], ...]} }    # source pixels

  * image folder: `frame_key` = the image file name; video: `frame_key = f"{i+1:06d}.jpg"` for 0-based frame index `i`
    (the names PHALP++'s frame dump uses);
  * every processed frame has an entry, also when empty; only person tracks; ids are positive ints, unique per identity over
    the clip.
* A one-line summary is printed at the end (frames, ids, seconds per frame).
* Online inference only; published checkpoints and default hyper-parameters.
* `sam*_gtinit` additionally take `--gt <gt pkl>` (the benchmark ground truth; the eval runner substitutes `{gt}`).

### Environments and paths

Trackers with conflicting dependencies run in their own Python environment. Point `$<NAME>_PYTHON` at that interpreter and
the adapter re-executes itself there (with the repository root on `PYTHONPATH`); without it, the current interpreter is used.
Upstream checkouts are given by `$<NAME>_ROOT` (or `--root`); they are imported by putting the checkout on `sys.path`
(`baselines/_common.add_repo`), which is how those research repositories are meant to be used. Defaults live under
`$PHALPPP_BASELINES` (default `$PHALPPP_WORK/baselines`, i.e. `./work/baselines`):

| adapter | interpreter | checkout (default) | checkpoint (default) |
|---|---|---|---|
| boosttrack | `$BOOSTTRACK_PYTHON` | pip `boxmot` | `$PHALPPP_BASELINES/boxmot/osnet_x0_25_msmt17.pt` (auto-downloaded by BoxMOT) |
| motip | `$MOTIP_PYTHON` | `$MOTIP_ROOT` (`MOTIP`) | `<root>/weights/r50_deformable_detr_motip_dancetrack.pth` |
| cameltrack | `$CAMELTRACK_PYTHON` | `$CAMELTRACK_ROOT` (`CAMELTrack`) | `<root>/pretrained_models/...` |
| sambamotr | `$SAMBAMOTR_PYTHON` | `$SAMBAMOTR_ROOT` (`sambamotr`) | `<root>/weights/dancetrack/dab_detr/sambamotr_dab_dancetrack.pth` |
| memotr | `$MEMOTR_PYTHON` | `$MEMOTR_ROOT` (`MeMOTR`) | `<root>/outputs/memotr_dancetrack/memotr_dancetrack.pth` |
| trackformer | `$TRACKFORMER_PYTHON` | `$TRACKFORMER_ROOT` (`trackformer`) | `<root>/models/mot17_crowdhuman_deformable_multi_frame/checkpoint_epoch_40.pth` |
| sam21_gtinit | `$SAM_PYTHON` | `$SAM2_ROOT` (`sam2`) | `<root>/checkpoints/sam2.1_hiera_large.pt` |
| sam3_gtinit | `$SAM_PYTHON` | `$SAM3_ROOT` (`sam3`) | `$SAM3_CKPT` (`sam3/sam3.pt`) |

The YOLO11x-seg detector is read from `$PHALPPP_CACHE/yolo/yolo11x-seg.pt` (`scripts/download_weights.py`); `--weights` overrides it.

## Licences (check before redistributing results or weights)

| tracker | upstream (commit used) | code licence | weights |
|---|---|---|---|
| Ultralytics trackers | `ultralytics==8.4.175` | **AGPL-3.0** | YOLO11x-seg: AGPL-3.0 (Ultralytics) |
| BoostTrack++ | `boxmot==25.0.0` (github.com/mikel-brostrom/boxmot) | **AGPL-3.0** | OSNet x0.25 MSMT17 (BoxMOT default) |
| MOTIP | github.com/MCG-NJU/MOTIP @ `ffc0e905ac196a603027eca8d18fb0dff48c8bcc` | Apache-2.0 | GitHub release v0.1 |
| CAMELTrack | github.com/TrackingLaboratory/CAMELTrack @ `46a74bb22a28d2d699b4c5c5e317a26d3b87f1e2`; `tracklab==1.3.24` | Apache-2.0; TrackLab MIT; KPR / torchreid MIT; rtmlib Apache-2.0 | HF `trackinglaboratory/*`; RTMPose (OpenMMLab) |
| SambaMOTR | github.com/mattiasegu/sambamotr @ `f1c139a653c00a55c0873a64d7c59a67d7dbad44` | MIT | HF `mattiasegu/sambamotr` (public) |
| MeMOTR | github.com/MCG-NJU/MeMOTR @ `eb7a177b9cbcb89742ec69b2545ab3af2ea31a80` | MIT | Google Drive (README) |
| TrackFormer | github.com/timmeinhardt/trackformer @ `e468bf156b029869f6de1be358bc11cd1f517f3c` | Apache-2.0 | TUM webshare zip |
| SAM 2.1 | github.com/facebookresearch/sam2 @ `2b90b9f5ceec907a1c18123530e92e794ad901a4` | Apache-2.0 (demo fonts excepted, see its README) | Apache-2.0 |
| SAM 3 | github.com/facebookresearch/sam3 @ `0570b3a5be9c4e694f23d85232fb55f4a6f1f7fc` | **SAM License** (Meta, custom, not OSI; requires acknowledging SAM in publications, trade-control terms) | **gated** HF repo `facebook/sam3` |

## Setup per tracker

All own-environment trackers were set up with Python 3.10, `torch==2.8.0` / `torchvision==0.23.0` (CUDA 12.8 wheels,
`--index-url https://download.pytorch.org/whl/cu128`). Build the CUDA op with `TORCH_CUDA_ARCH_LIST` set to your GPU.

### Ultralytics trackers, FaceID
No extra setup (PHALP++ environment). `botsort_reid` = BoT-SORT with `with_reid: True` (`baselines/botsort_reid.yaml`,
`model: auto`: appearance features from the YOLO detector).

    python -m baselines.run_ultra_tracker --tracker tracktrack --source clip.mp4 --out runs/tracktrack/clip
    python -m baselines.run_faceid --source clip.mp4 --out runs/faceid/clip          # needs the PHALP++ face weights

FaceID uses the PHALP++ face stack (antelopev2 detection, AdaFace recogniser, head-zone gate) and needs the same weights as
`track.py`. On footage with tiny faces (e.g. DanceTrack, ~15 px) it outputs nothing by design (faces below 20 px get quality 0).

### BoostTrack++ (BoxMOT)

    python3.10 -m venv venvs/boosttrack && P=venvs/boosttrack/bin/pip
    $P install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
    $P install boxmot==25.0.0 ultralytics==8.4.175 joblib
    BOOSTTRACK_PYTHON=venvs/boosttrack/bin/python python -m baselines.run_boosttrack --source clip.mp4 --out runs/boosttrack/clip

The BoxMOT packaged `boosttrack.yaml` (= BoostTrack++ settings) is used, not the constructor defaults (plain BoostTrack). The
ReID model `osnet_x0_25_msmt17.pt` is downloaded by BoxMOT on first use (Google Drive, needs internet once). The original
BoostTrack repository uses per-benchmark FastReID models; the generic BoxMOT default is used instead (nothing dataset-tuned).

### MOTIP

    git clone https://github.com/MCG-NJU/MOTIP $PHALPPP_BASELINES/MOTIP && cd $PHALPPP_BASELINES/MOTIP && git checkout ffc0e905
    # torch >= 2.6 build fix in models/ops/src/cuda/ms_deform_attn_cuda.cu (2 places):
    #   AT_DISPATCH_FLOATING_TYPES(value.type(), ...)  ->  AT_DISPATCH_FLOATING_TYPES(value.scalar_type(), ...)
    python3.10 -m venv venvs/motip; venvs/motip/bin/pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
    venvs/motip/bin/pip install pyyaml tqdm matplotlib scipy pandas accelerate einops opencv-python-headless joblib "numpy<2.3"
    (cd models/ops && TORCH_CUDA_ARCH_LIST=<arch> ../../../venvs/motip/bin/python setup.py build install)
    mkdir -p weights && wget -P weights https://github.com/MCG-NJU/MOTIP/releases/download/v0.1/r50_deformable_detr_motip_dancetrack.pth
    MOTIP_PYTHON=venvs/motip/bin/python python -m baselines.run_motip --source clip.mp4 --out runs/motip/clip

DanceTrack-trained checkpoint (no MOT17 MOTIP checkpoint is published); `--checkpoint sportsmot` uses the SportsMOT release.
FP32 only (the op dispatches float / double). At most 50 concurrent tracks (ID vocabulary). The frame size must not change.

### CAMELTrack

    git clone https://github.com/TrackingLaboratory/CAMELTrack $PHALPPP_BASELINES/CAMELTrack && cd $_ && git checkout 46a74bb2
    python3.10 -m venv venvs/cameltrack; venvs/cameltrack/bin/pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
    venvs/cameltrack/bin/pip install -e .           # tracklab 1.3.24, KPR / torchreid from victorjoos/keypoint_promptable_reidentification
    venvs/cameltrack/bin/pip uninstall -y onnxruntime && venvs/cameltrack/bin/pip install onnxruntime-gpu==1.23.2
    # pretrained_models/: camel/camel_bbox_app_kps_global.ckpt (HF trackinglaboratory/CAMELTrack),
    #   reid/kpr_dancetrack_sportsmot_posetrack21_occludedduke_market_split0.pth.tar (HF trackinglaboratory/keypoint_promptable_reid),
    #   rtmpose/rtmpose-m_simcc-body7_pt-body7_420e-256x192-e48f03d0_20230504.onnx (OpenMMLab; downloaded by rtmlib if absent)
    CAMELTRACK_PYTHON=venvs/cameltrack/bin/python python -m baselines.run_cameltrack --source clip.mp4 --out runs/cameltrack/clip

The jointly trained `global` CAMEL checkpoint (DanceTrack + SportsMOT + MOT17 + PoseTrack21) is the repository default and is
used for every benchmark; `--checkpoint camel_bbox_app_kps_dancetrack.ckpt` switches. KPR and CAMEL were trained on
DanceTrack / MOT17 / SportsMOT / PoseTrack21 train splits, so those benchmarks are in-domain for CAMELTrack. The paper's
detector (dataset-specific YOLOX-X) is replaced by the shared YOLO11x-seg detections; `--detector native` runs CAMELTrack's demo
pipeline (YOLO11m-pose).

### SambaMOTR

    git clone https://github.com/mattiasegu/sambamotr $PHALPPP_BASELINES/sambamotr && cd $_ && git checkout f1c139a6
    # build fix in models/ops/src/cuda/ms_deform_attn_cuda.cu (2 places): value.type() -> value.scalar_type()
    python3.10 -m venv venvs/sambamotr; venvs/sambamotr/bin/pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
    venvs/sambamotr/bin/pip install "numpy<2" opencv-python-headless pyyaml scipy einops joblib matplotlib tqdm ninja
    (cd models/ops && TORCH_CUDA_ARCH_LIST=<arch> ../../../venvs/sambamotr/bin/python -m pip install --no-build-isolation .)
    wget -P weights/dancetrack/dab_detr https://huggingface.co/mattiasegu/sambamotr/resolve/main/sambamotr_pretrained/dancetrack/dab_detr/sambamotr_dab_dancetrack.pth
    SAMBAMOTR_PYTHON=venvs/sambamotr/bin/python python -m baselines.run_sambamotr --source clip.mp4 --out runs/sambamotr/clip

The README's DAB link names the file `sambamotr_dancetrack.pth`; the actual file is `sambamotr_dab_dancetrack.pth`.
`--variant def`: `.../dancetrack/def_detr/sambamotr_dancetrack.pth` into `weights/dancetrack/def_detr/`. DanceTrack-only model.

### MeMOTR

    git clone https://github.com/MCG-NJU/MeMOTR $PHALPPP_BASELINES/MeMOTR && cd $_ && git checkout eb7a177b
    # torch 2.x build fixes in models/ops/src: x.type().is_cuda() -> x.is_cuda(); AT_DISPATCH_FLOATING_TYPES(x.type(), ...) ->
    #   x.scalar_type(); .data<T>() -> .data_ptr<T>(); in ms_deform_im2col_cuda.cuh #include <THC/THCAtomics.cuh> -> <ATen/cuda/Atomic.cuh>
    python3.10 -m venv venvs/memotr; venvs/memotr/bin/pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
    venvs/memotr/bin/pip install opencv-python-headless "numpy<2" joblib pyyaml einops scipy matplotlib tqdm ninja
    (cd models/ops && TORCH_CUDA_ARCH_LIST=<arch> ../../../venvs/memotr/bin/pip install --no-build-isolation .)
    gdown 1_Xh-TDwwDIeacVEywwlYNvyRmhTKB5K2 -O outputs/memotr_dancetrack/memotr_dancetrack.pth   # DanceTrack, DAB-D-DETR
    MEMOTR_PYTHON=venvs/memotr/bin/python python -m baselines.run_memotr --source clip.mp4 --out runs/memotr/clip

The model config `outputs/memotr_dancetrack/train/config.yaml` ships with the repository. DanceTrack-only model.

### TrackFormer

    git clone https://github.com/timmeinhardt/trackformer $PHALPPP_BASELINES/trackformer && cd $_ && git checkout e468bf15
    # build fixes in src/trackformer/models/ops/src (as for MeMOTR); wrap `from visdom import Visdom` in
    #   src/trackformer/util/misc.py in try/except (visdom is only used for training plots)
    python3.10 -m venv venvs/trackformer; venvs/trackformer/bin/pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
    venvs/trackformer/bin/pip install "numpy<2" scipy opencv-python-headless pillow pyyaml joblib pycocotools ninja tqdm
    (cd src/trackformer/models/ops && TORCH_CUDA_ARCH_LIST=<arch> ../../../../../venvs/trackformer/bin/python setup.py build install)
    wget https://vision.in.tum.de/webshare/u/meinhard/trackformer_models_v1.zip && unzip trackformer_models_v1.zip 'models/mot17_crowdhuman_deformable_multi_frame/*'
    TRACKFORMER_PYTHON=venvs/trackformer/bin/python python -m baselines.run_trackformer --source clip.mp4 --out runs/trackformer/clip

The upstream `requirements.txt` (torch 1.5-era pins) is not needed; the adapter drives `Tracker` directly. MOT17 pedestrian
model; re-identification bridges gaps of at most 5 frames (published `inactive_patience`).

### SAM 2.1 / SAM 3 (ground-truth initialised)

    python3.10 -m venv venvs/sam; venvs/sam/bin/pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
    venvs/sam/bin/pip install "numpy==1.26.4" opencv-python-headless==4.10.0.84 pillow timm hydra-core huggingface_hub "setuptools<81" \
        psutil decord pycocotools einops scipy joblib
    git clone https://github.com/facebookresearch/sam2 $PHALPPP_BASELINES/sam2 && cd $_ && git checkout 2b90b9f && venvs/sam/bin/pip install --no-build-isolation -e .
    wget -P checkpoints https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt
    git clone https://github.com/facebookresearch/sam3 $PHALPPP_BASELINES/sam3 && cd $_ && git checkout 0570b3a && venvs/sam/bin/pip install -e .
    # SAM 3 weights: request access to https://huggingface.co/facebook/sam3, accept the SAM License, log in, then
    huggingface-cli download facebook/sam3 sam3.pt --local-dir $PHALPPP_BASELINES/sam3     # = default $SAM3_CKPT
    SAM_PYTHON=venvs/sam/bin/python python -m baselines.run_sam21_gtinit --source clip.mp4 --out runs/sam21/clip --gt clip_gt.pkl
    SAM_PYTHON=venvs/sam/bin/python python -m baselines.run_sam3_gtinit  --source clip.mp4 --out runs/sam3/clip  --gt clip_gt.pkl

sam3 needs `numpy<2` (keep numpy 1.26.4 / opencv 4.10) and `setuptools<81` (`pkg_resources`). Per-frame cost grows with the
number of identities ever prompted (objects that left are still propagated, by protocol); memory stays bounded.

## Caveats
* The end-to-end trackers (MOTIP, SambaMOTR, MeMOTR) only have DanceTrack / SportsMOT checkpoints and TrackFormer only a MOT17
  one; none handles shot cuts. Their numbers on TV / film footage include that domain gap; no tracker was re-trained.
* Several adapters stream the video and trim tracker histories that upstream keeps forever (documented in each docstring); the
  trimming only drops entries upstream never reads again.
