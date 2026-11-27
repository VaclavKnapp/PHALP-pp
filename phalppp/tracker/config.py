"""Configuration of the PHALP++ tracker.

``PHALPPPConfig`` extends PHALP's ``FullConfig`` (``phalppp/phalp/configs/base.py``: ``video.*``, ``phalp.*``, ``face.*``,
``memory.*``, ...) with the component groups below.  Every option defaults to the base PHALP / PHALP++ behaviour; the
released model is ``configs/phalppp.yaml``.  Options marked *ablation* are kept so the paper's ablations can be re-run;
the released configuration leaves them off.
"""
from dataclasses import dataclass, field
from typing import Optional

from phalppp.paths import YOLO_DIR
from phalppp.phalp.configs.base import FullConfig


@dataclass
class DetectorConfig:
    # yolo11x_seg / yolo11l_seg   Ultralytics YOLO11 instance segmentation (released model: yolo11x_seg)
    # vitdet_h / vitdet_h_fp16    PHALP's ViTDet-H cascade Mask R-CNN (needs detectron2), fp32 / fp16 autocast
    name: str = "vitdet_h"
    # Kept detections.  None -> per-detector operating point: ViTDet 0.8 (base PHALP), YOLO11 0.3
    # (same ground-truth person recall as ViTDet at 0.8, fewer false positives).
    score_th: Optional[float] = None
    imgsz: int = 1024              # short edge (ViTDet) / inference size (YOLO)
    contain_nms: float = 0.0       # YOLO: suppress a box lying >= this fraction inside a higher-scoring box (0 = off)
    # Ablation: second detection tier [low_score_th, score_th) used only by the 2-D rescue pass (assoc.rescue_*). None = off.
    low_score_th: Optional[float] = None
    weights_dir: str = YOLO_DIR


@dataclass
class ShotConfig:
    # pyscenedetect_adaptive   base PHALP (PySceneDetect AdaptiveDetector)
    # transnetv2               TransNetV2 shot-boundary network (released model)
    # none                     no cuts
    name: str = "pyscenedetect_adaptive"
    transnet_th: float = 0.3


@dataclass
class FaceFixConfig:
    # PHALP frames are BGR (OpenCV) while the base FaceExtractor assumes RGB; with bgr_input=True InsightFace sees BGR as it expects.
    bgr_input: bool = True
    # Geometric face-to-body gate: the face centre must lie in the top `head_zone` fraction of the body box and the face
    # height must be within `size_ratio` of the body height.  0 = off.
    head_zone: float = 0.0
    size_ratio_min: float = 0.06
    size_ratio_max: float = 0.60
    mask_min_coverage: Optional[float] = None    # override face.mask_min_coverage (base 0.3)
    # Memory-side guard: a matched detection's face is not admitted into its track's bank when it fits another co-visible
    # track's bank better by `exclusive_margin` (0 = off).
    exclusive_margin: float = 0.0
    exclusive_min_sim: float = 0.35
    # Face recogniser: "insightface" = the face.model_name pack's own ArcFace head (base behaviour); "adaface" = CVLface
    # AdaFace IR-101 (WebFace12M) re-embeds every detected face from its 5 landmarks (512-d, same thresholds).
    # "kprpe12m" / "kprpe4m" (CVLface ViT-B + KP-RPE) are supported if their weights are installed.
    recognizer: str = "insightface"


@dataclass
class AppearanceConfig:
    # Body embedding stored in the memory bank (cross-shot appearance fallback / appearance re-identification).
    # hmar                 PHALP's texture autoencoder code (base behaviour)
    # clipreid_msmt17_sie  CLIP-ReID ViT-B/16 + SIE/OLP fine-tuned on MSMT17 (released model)
    # clipreid_msmt17 / clipreid_market / clip_b16 / clip_l14 / dinov2_b14   alternatives used in the ablations
    name: str = "hmar"
    # memory.appe_sim_threshold for a non-HMAR embedding (None -> appearance.DEFAULT_TAU_APPE)
    tau_appe: Optional[float] = None


@dataclass
class AssocConfig:
    # Ablation: camera-set-up (shot / reverse-shot) spatial prior at cuts
    setup_memory: bool = False
    setup_sim_th: float = 0.90        # cosine between global frame embeddings to call it the same camera set-up
    setup_iou_th: float = 0.30        # detection must overlap the track's position in that set-up
    setup_appe_th: float = 0.60       # ... and look alike (memory appearance cosine)
    # Ratio test at cuts: a cut match must beat the runner-up candidate for that detection by this margin (0 = off)
    cut_margin: float = 0.0
    # Ablation: learned pairwise association scorer (tracker/learned_assoc.py)
    gt_pkl: Optional[str] = None          # ground truth for pair labelling (collection runs only)
    collect_pairs: Optional[str] = None   # write (features, label) pairs of every decision to this .npz
    learned_model: Optional[str] = None   # trained scorer json -> replaces the hand-set costs
    p_intra: Optional[float] = None       # acceptance probabilities per stage (None = thresholds stored in the model json)
    p_cut: Optional[float] = None
    p_reid: Optional[float] = None
    p_merge: Optional[float] = None
    gate: str = "learned"                 # learned | fixed | both | rank_fixed | learned_either | shape | odds (see memory_patch.LearnedTracker)
    shape_k: float = 2.0
    shape_gate: str = "shaped"
    shape_p_clip: float = 0.02
    # Intra-shot assignment rule: hungarian (base) | greedy | track_iter | track_iter_conflict
    assign: str = "hungarian"
    assign_levels: int = 3
    # Track-aware initialisation: no new track from a detection whose box overlaps (IoU >= tai_iou) a live track updated
    # within tai_max_tsu frames (0 = off)
    tai_iou: float = 0.0
    tai_max_tsu: int = 30
    # Ablation: 2-D constant-velocity IoU rescue pass for tracks / detections left unmatched (0 = off)
    rescue_iou: float = 0.0
    rescue_max_tsu: int = 30
    rescue_low: bool = True


@dataclass
class MemXConfig:
    """Alternative memory designs (tracker/memory_designs.py), all used only in ablations; off by default."""
    # Face-bank similarity at cuts and in re-identification: max (PHALP++ Eq. 6) | topk | purge | mix | prototype
    face_agg: str = "max"
    face_agg_k: int = 3
    purge_sim: float = 0.30
    purge_min_entries: int = 4
    # Late binding: uncertain cut matches are deferred and decided later from bank-to-bank evidence (0 = off)
    late_bind_band: float = 0.0
    late_bind_appe: bool = False
    late_bind_k: int = 3
    late_bind_max_age: int = 45
    late_bind_th: float = 0.40
    late_bind_margin: float = 0.05
    late_bind_appe_th: float = 0.70
    late_bind_reject_th: float = -1.0
    late_bind_ambiguous: bool = True
    # Mutual-nearest-neighbour re-identification
    reid_mutual: bool = False
    # Birth-time re-identification (replaces young-track absorption)
    birth_reid: bool = False
    birth_window: int = 45
    birth_face_th: float = 0.45
    birth_use_appe: bool = False
    birth_appe_th: float = 0.70
    retired_birth_only: bool = False
    # Time-decayed appearance similarity, exp(-gap / T) seconds (<= 0 = off)
    appe_decay_T: float = 0.0
    appe_decay_fps: float = 24.0
    # Soft cuts: TransNetV2 probabilities in [soft_cut_lo, soft_cut_hi) (0 = off)
    soft_cut_lo: float = 0.0
    soft_cut_hi: float = 0.5


@dataclass
class ARMemConfig:
    """Learned identity-memory reader at the memory stage (phalppp/armem).  Off unless `model` is set."""
    model: Optional[str] = None       # reader checkpoint (training/train_armem.py); absolute, cwd-relative or $PHALPPP_CACHE-relative path
    appe_pca: Optional[str] = None    # appearance PCA basis of the reader (None: next to the checkpoint, else $PHALPPP_CACHE/phalppp/)
    prob: str = "softmax"             # softmax: per detection over [candidate tracks, NEW] | sigmoid: per-pair P(same)
    # replace: -log p is the cost at cuts and re-identification | rank: PHALP++'s rule decides which candidates are
    # admissible, the reader ranks them (released model) | gate: the reader decides admissibility, face similarity ranks
    mode: str = "replace"
    p_cut: Optional[float] = None     # acceptance probabilities (None = the checkpoint's threshold)
    p_reid: Optional[float] = None
    defer_band: float = 0.0           # ablation (with memx.late_bind_band > 0): defer cut matches with p < p_cut + band
    mode_reid: str = ""               # decision mode for within-shot re-identification (empty = same as mode)
    reid_appe_gate: float = 0.0       # rank mode: re-id candidates also pass the rule gate on body appearance >= this (0 = off)
    merge_noface: bool = False        # reader merges also for tracks that only have appearance in their banks
    merge: bool = False               # young-track absorption decided by the reader
    p_merge: Optional[float] = None   # acceptance probability for reader merges (None = the re-id threshold)
    drop: str = ""                    # test-time modality ablation of the reader input: "face", "appe" or "face+appe"


@dataclass
class OfflineConfig:
    """Offline identity clustering after tracking (phalppp/offline.py); used only with ``tracking_mode=offline``.
    The defaults are the released configuration (selected on clips outside the benchmark)."""
    tau: float = 0.30                 # two clusters are merged while the cosine of their mean faces is at least this
    q_min: float = 0.1                # faces below this quality do not enter a track's mean face
    gamma: float = 1.0                # a face is weighted by quality ** gamma
    co_iou: float = 0.2               # two tracks in one frame count as two people when their boxes overlap less than this (IoU)
    co_frames: int = 20               # ... and a pair seen like that in more than this many frames is not merged,
    hi: float = 0.6                   # unless the mean faces are nearly identical (cosine >= hi)
    rho: float = 0.25                 # and the overlap is at most this fraction of the shorter cluster's length
    appearance: bool = True           # tracks without a usable face join a face cluster by CLIP-ReID appearance
    a_tau: float = 0.8                # appearance cosine (memory reader's PCA space) needed to join
    a_margin: float = 0.1             # ... and the lead over the best match in any other cluster
    a_window: int = 1000              # ... to a track of the cluster at most this many frames away
    appe_pca: Optional[str] = None    # appearance PCA basis (None: armem.appe_pca, else $PHALPPP_CACHE/phalppp/appe_pca_clipreid.npz)
    keep_online: bool = False         # keep the online results as results/<name>_online.pkl next to the clustered file


@dataclass
class PHALPPPConfig(FullConfig):
    base_tracker: str = "PHALPPP"
    # online   causal tracking (the paper's main results)
    # offline  online tracking, then split identities are merged by clustering the finished tracks (phalppp/offline.py)
    tracking_mode: str = "online"
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    shots: ShotConfig = field(default_factory=ShotConfig)
    facefix: FaceFixConfig = field(default_factory=FaceFixConfig)
    appearance: AppearanceConfig = field(default_factory=AppearanceConfig)
    assoc: AssocConfig = field(default_factory=AssocConfig)
    memx: MemXConfig = field(default_factory=MemXConfig)
    armem: ARMemConfig = field(default_factory=ARMemConfig)
    offline: OfflineConfig = field(default_factory=OfflineConfig)
