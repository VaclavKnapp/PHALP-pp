from dataclasses import dataclass, field
import os
from typing import Dict, List, Optional

import hydra
from omegaconf import MISSING

from phalppp.paths import CACHE as CACHE_DIR   # $PHALPPP_CACHE (default ~/.cache/phalppp); PHALP assets live in <cache>/phalp

@dataclass
class VideoConfig:
    source: str = MISSING
    output_dir: str = 'outputs/'
    extract_video: bool = True
    base_path: Optional[str] = None
    start_frame: int = -1
    end_frame: int = -1                  # -1 = process the whole video; any positive value caps it
    useffmpeg: bool = False

    # this will be used if extract_video=False
    start_time: str = '0s'
    end_time: str = '10s'


@dataclass
class PHALPConfig:
    predict: str = 'TPL'
    pose_distance: str = 'smpl'
    distance_type: str = 'EQ_019'
    alpha: float = 0.1
    low_th_c: float = 0.8
    hungarian_th: float = 100.0
    track_history: int = 7
    # Tracks that miss this many frames in a row are deleted.  Default 50 (~2 s
    # at 24 fps) is too aggressive for TV-show occlusions where a character
    # often goes off-camera for several seconds before returning.  200 ≈ 8 s
    # tolerance, which still expires genuinely-gone tracks before they
    # accumulate stale state.
    max_age_track: int = 200
    n_init: int = 5
    encode_type: str = '4c'
    past_lookback: int = 1
    detector: str = 'vitdet'
    shot: int = 0
    start_frame: int = -1
    end_frame: int = -1                  # -1 = until the end (only used when start_frame != -1)

    small_w: int = 50
    small_h: int = 100

    # ByteTrack-style two-threshold association.  Detections with score in
    # [byte_low_th, low_th_c) are kept as "low-confidence": they can only be
    # matched to tracks that the high-confidence pass left unmatched and
    # never start a new track.  This keeps a track alive through partial
    # occlusion, when the detector score dips.  -1 (default) disables it.
    byte_low_th: float = -1.0

    # Store the HMAR appearance embedding (4096 float32 = 16 KB per person
    # per frame) in the output pkl.  Needed only for offline tau_appe tuning;
    # turn off for long videos to keep the pkl / RAM footprint small.
    save_appe: bool = True

    # --- PHALP++ extensions ---
    # 'vanilla'     -> original PHALP (no face, no memory).
    # 'face'        -> adds face identity as a 5th modality (Eq. 5 of the paper).
    # 'phalp_plus'  -> full system: face + quality-aware memory bank + shot-aware dual-mode
    #                   association (Eqs. 5, 6, 7, 8, 9, 10 + Algorithm 1 of the paper).
    mode: str = 'vanilla'

    # Intra-shot cost recipe weights (overrides the hardcoded EQ_019/EQ_010
    # constants in nn_matching._pdist when set).  Default `None` keeps the
    # original distance_type recipe.  The closed-loop IDF1 tuner
    # (closed-loop IDF1 tuning) found the original EQ_019
    # weights are already near-optimal on Holly s03 -- the per-frame TP/FP
    # proxy that originally pushed these away (commit-once-revert) was
    # misleading.  Override here only when you have multi-clip closed-loop
    # evidence that a different recipe genuinely improves IDF1.
    beta_appe:  Optional[float] = None
    beta_pose:  Optional[float] = None
    beta_loc:   Optional[float] = None
    beta_near:  Optional[float] = None
    pose_clamp: Optional[float] = None


@dataclass
class FaceConfig:
    # InsightFace / ArcFace configuration.
    # The face encoder is the 512-dim ArcFace (ResNet-100) face embedding from the
    # InsightFace project; the detector is the packaged RetinaFace.
    enabled: bool = False                 # auto-forced by mode != 'vanilla'
    model_name: str = 'buffalo_l'         # insightface model bundle (RetinaFace + ArcFace R100)
    det_size: int = 640                   # RetinaFace input size (square)
    det_thresh: float = 0.5               # detector score threshold
    embedding_dim: int = 512              # ArcFace R100 -> 512-d
    quality_threshold: float = 0.1        # tau_q: quality required for a face to contribute
    # beta_face: STRENGTH of the (signed, bounded, quality-gated) intra-shot
    # face term (see nn_matching._face_multiplier_intra_shot).  Unlike the
    # paper's purely-penalty `(1 + beta_4 * d_face)`, the new term can BOTH
    # reward confident matches (cost shrinks) and penalise mismatches (cost
    # grows mildly), so a higher beta no longer risks breaking tracks.
    # The multiplier is clamped to [1 - face_max_dev, 1 + face_max_dev].
    beta_face: float = 4.0
    # Face quality at which the term reaches FULL strength (i.e. beta_eff
    # == beta_face).  Below this, the term is linearly attenuated toward 0
    # at quality_threshold.  Effect: noisy/sub-resolution faces don't
    # influence the cost.
    tau_q_strong: float = 0.5
    # Cosine similarity that's treated as "neither agree nor disagree".
    # sim > sim_neutral -> reward; sim < sim_neutral -> penalty.
    face_sim_neutral: float = 0.5
    # Maximum deviation of the face multiplier from 1.0.  With max_dev=0.5
    # the multiplier is clamped to [0.5, 1.5] -- a face can at most halve
    # the cost (full reward) or 1.5x it (full penalty), nothing more.
    # This guarantees the face term cannot single-handedly break a match
    # by inflating the cost past hungarian_th.
    face_max_dev: float = 0.5
    # InsightFace device.  None (default) derives it from `device`:
    # 'cuda:N' -> N, 'cuda' -> 0, 'cpu'/'mps' -> -1 (CPU ONNX runtime).
    ctx_id: Optional[int] = None
    lazy_init: bool = True                # load InsightFace on first call (avoids CPU overhead when mode='vanilla')
    # Which buffalo_l models to load.  Only detection + recognition are
    # used; the landmark / gender-age heads cost three extra inferences per
    # face for nothing.
    allowed_modules: List[str] = field(default_factory=lambda: ["detection", "recognition"])
    # Where RetinaFace runs: 'crop' = once per body crop (paper set-up, best
    # recall on small faces), 'frame' = once per frame (one detector pass
    # however many people are visible; faces below ~15 px after the resize
    # to det_size may be missed).
    detect_mode: str = "crop"
    # Face-to-body assignment (see face_extractor.py).  A candidate face is
    # only accepted for a body if at least `mask_min_coverage` of its box
    # lies inside that body's segmentation mask, and the same physical face
    # (IoU >= face_iou_dedup across body crops) is given to one body only.
    use_masks: bool = True
    mask_min_coverage: float = 0.3
    face_iou_dedup: float = 0.5
    # Frontalness factor on the face quality, from the five RetinaFace
    # landmarks: |nose_x - eye_mid_x| / interocular distance is ~0.5*tan(yaw).
    # Full weight up to frontal_full (~30 deg), zero from frontal_zero
    # (~60 deg): ArcFace embeddings of strong profiles are unreliable and
    # should neither enter the bank nor drive the cost.
    use_frontalness: bool = True
    frontal_full: float = 0.3
    frontal_zero: float = 0.9
    # Size-aware quality penalty.  ArcFace is trained on 112x112; faces
    # whose smaller side is below `face_min_side` are downweighted to 0,
    # those above `face_full_side` keep det_score, and a linear ramp in
    # between.  Defaults calibrated against Hannah BBT footage where p25=48,
    # p50=63, p75=84 px on the smaller side -- a stricter ramp would empty
    # most banks.  These admit ~80% of faces while still rejecting faces
    # too small to produce reliable ArcFace embeddings.
    face_min_side: float = 20.0
    face_full_side: float = 60.0


@dataclass
class MemoryConfig:
    # Quality-aware memory bank (Sec. 3.3 of the paper).
    enabled: bool = False                       # auto-forced by mode == 'phalp_plus'
    face_bank_size: int = 30                    # K_face
    appe_bank_size: int = 20                    # K_appe
    # tau_face: data-driven from PRED-vs-GT analysis on Hannah BBT pkls
    # (HOLLY s03 + MICKEY s04, ~9000 (track, det) pairs labelled by GT
    # character).  Optimum TPR-FPR sits at 0.25 (recall 88%, false-merge
    # 9%); 0.30 trades ~5pp recall for ~2pp safer FPR -- a more
    # conservative operating point against cross-character merges at
    # shot frames.
    face_sim_threshold: float = 0.30            # tau_face (Eq. 7)
    appe_sim_threshold: float = 0.5             # tau_appe (Eq. 8)
    appe_distance_scale: float = 1.5            # 1.5x penalty in Eq. 8
    # K_top in Eq. 6.  -1 (default) means "use every stored face" --
    # equivalent to the paper's Eq. 6 with K_top = |F_i|.  Set to a positive
    # integer to restrict the comparison to the K highest-quality entries
    # (paper's example uses K_top=5, but with best-in-worst-out admission
    # the bank already only contains high-quality faces, so K_top<|F_i|
    # rarely helps).
    face_top_k: int = -1
    # Size-aware face matching exponent: when a query face arrives with
    # smaller-side size S_q and a bank entry has size S_e, the entry is
    # scored by quality * (min(S_q, S_e) / max(S_q, S_e))^face_size_weight.
    # 0.0 = ignore size, 1.0 = linear, 2.0 = quadratic emphasis on same-size.
    face_size_weight: float = 1.0
    # When True the tracker records a per-frame `memory_diag` entry into the
    # output pkl: every active track's bank-entry metadata, the cost matrix,
    # the matching decisions, and (only on shot frames) full embeddings of
    # the bank + per-detection face embeddings.  The pkl alone then suffices
    # to reproduce / debug any cross-shot match decision offline
    # (offline replay / tuning needs it).  Off by default: on a long
    # video the per-frame records dominate RAM and pkl size.
    save_diag: bool = False
    # Face-bank diversity: a new face whose cosine similarity to a stored
    # entry is >= face_dedup_sim replaces that entry if it is better and is
    # dropped otherwise, so the bank keeps the best exemplar of each
    # distinct view instead of 30 copies of one close-up.  >= 1.0 disables.
    face_dedup_sim: float = 0.9
    # Appearance embeddings of detections whose box overlaps another
    # detection with IoU >= appe_max_overlap are kept out of the bank: the
    # HMAR texture of an occluded person is partly somebody else's.  >= 1
    # disables the gate.
    appe_max_overlap: float = 0.6

    # --- Long-range re-identification (every frame, not just at cuts) ---
    # Detections that the spatial association could not explain are
    # compared, face first, with the memory of tracks that are currently
    # lost (missed this frame, or dormant since a cut) and with the retired
    # gallery.  A hit continues the old identity.
    reid_enabled: bool = True
    reid_face_sim_threshold: float = 0.4        # stricter than tau_face: no spatial prior here
    reid_min_face_quality: float = 0.2          # tiny faces cannot trigger a re-id
    reid_use_appe: bool = False                 # appearance-only re-id (no face) -- risky
    reid_appe_sim_threshold: float = 0.7
    # Tracks that are alive across a cut but not re-identified at the cut
    # become dormant: their location/pose predictions belong to the old
    # shot, so they sit out of spatial matching until identity evidence
    # (next cut, or re-id above) brings them back.
    dormant_after_shot: bool = True
    # Young-track absorption: a track younger than merge_max_age frames whose
    # face bank matches a lost/retired identity (mean of the top-merge_top_n
    # per-face best similarities >= merge_face_sim_threshold) is merged into
    # it and the frames it already emitted are relabelled.
    merge_young_tracks: bool = True
    merge_face_sim_threshold: float = 0.45
    merge_max_age: int = 30
    merge_top_n: int = 3
    # Retired gallery: confirmed tracks that exceed max_age_track keep their
    # id + face memory (history dropped) so they can be revived much later.
    retire_tracks: bool = True
    retired_max: int = 500
    retired_min_faces: int = 1          # bank entries needed (dedup can leave a clean single view with 1)
    # Solver at shot frames.  Default 'cosine': for each detection, find
    # the track whose memory bank gives the highest cosine similarity
    # (face primary, appearance fallback per Eqs. 6-8).  If sim is above
    # the threshold, bind detection to that track.  Otherwise create a
    # new track.  Conflicts (two detections preferring the same track)
    # are resolved by similarity priority -- the highest-sim binding
    # wins, the loser falls through to its next best track or becomes a
    # new track.  This is "memory bank distance" per Sec. 3.3 of the
    # paper -- pure per-pair cosine matching, no Hungarian.
    #
    # 'hungarian' is available as an alternative solver that runs the
    # global one-to-one assignment on the same memory-bank cost matrix
    # (paper Algorithm 1 line 7 reads `Hungarian(C, tau_th)`, so this is
    # technically what's written there).  In sparse-INF cost matrices the
    # two often agree, but they diverge when Hungarian prefers a globally
    # cheaper trade-off over the locally best pair.
    cross_shot_match: str = "cosine"


@dataclass
class PosePredictorConfig:
    config_path: str = f"{CACHE_DIR}/phalp/weights/pose_predictor.yaml"
    weights_path: str = f"{CACHE_DIR}/phalp/weights/pose_predictor.pth"
    mean_std: str = f"{CACHE_DIR}/phalp/3D/mean_std.npy"

@dataclass
class AVAConfig:
    ava_labels_path: str = f"{CACHE_DIR}/phalp/ava/ava_labels.pkl"
    ava_class_mappping_path: str = f"{CACHE_DIR}/phalp/ava/ava_class_mapping.pkl"

@dataclass
class HMRConfig:
    hmar_path: str = f"{CACHE_DIR}/phalp/weights/hmar_v2_weights.pth"

@dataclass
class RenderConfig:
    enable: bool = True
    type: str = 'HUMAN_MESH' # options: HUMAN_MESH, HUMAN_MASK, HUMAN_BBOX
    up_scale: int = 2
    res: int = 256
    side_view_each: bool = False
    metallicfactor: float = 0.0
    roughnessfactor: float = 0.7
    colors: str = "phalp"
    head_mask: bool = False
    head_mask_path: str = f"{CACHE_DIR}/phalp/3D/head_faces.npy"
    output_resolution: int = 1440
    fps: int = 30
    blur_faces: bool = False
    show_keypoints: bool = False

@dataclass
class PostProcessConfig:
    apply_smoothing: bool = True
    phalp_pkl_path: str = '_OUT/videos_v0'
    save_fast_tracks: bool = False

@dataclass
class SMPLConfig:
    MODEL_PATH: str = f"{CACHE_DIR}/phalp/3D/models/smpl/"
    GENDER: str = 'neutral'
    MODEL_TYPE: str = 'smpl'
    NUM_BODY_JOINTS: int = 23
    JOINT_REGRESSOR_EXTRA: str = f"{CACHE_DIR}/phalp/3D/SMPL_to_J19.pkl"
    TEXTURE: str = f"{CACHE_DIR}/phalp/3D/texture.npz"

# Config for HMAR
@dataclass
class SMPLHeadConfig:
    TYPE: str = 'basic'
    POOL: str = 'max'
    SMPL_MEAN_PARAMS: str = f"{CACHE_DIR}/phalp/3D/smpl_mean_params.npz"
    IN_CHANNELS: int = 2048

@dataclass
class BackboneConfig:
    TYPE: str = 'resnet'
    NUM_LAYERS: int = 50
    MASK_TYPE: str = 'feat'

@dataclass
class TransformerConfig:
    HEADS: int = 1
    LAYERS: int = 1
    BOX_FEATS: int = 6

@dataclass
class ModelConfig:
    IMAGE_SIZE: int = 256
    SMPL_HEAD: SMPLHeadConfig = field(default_factory=SMPLHeadConfig)
    BACKBONE: BackboneConfig = field(default_factory=BackboneConfig)
    TRANSFORMER: TransformerConfig = field(default_factory=TransformerConfig)
    pose_transformer_size: int = 2048

@dataclass
class ExtraConfig:
    FOCAL_LENGTH: int = 5000

@dataclass
class FullConfig:
    seed: int = 42
    track_dataset: str = "demo"
    device: str = "cuda"
    base_tracker: str = "PHALP"
    train: bool = False
    debug: bool = False
    use_gt: bool = False
    overwrite: bool = True
    task_id: int = -1
    num_tasks: int = 100
    verbose: bool = False
    detect_shots: bool = False
    video_seq: Optional[str] = None

    # Fields
    video: VideoConfig = field(default_factory=VideoConfig)
    phalp: PHALPConfig = field(default_factory=PHALPConfig)
    face: FaceConfig = field(default_factory=FaceConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    pose_predictor: PosePredictorConfig = field(default_factory=PosePredictorConfig)
    ava_config: AVAConfig = field(default_factory=AVAConfig)
    hmr: HMRConfig = field(default_factory=HMRConfig)
    render: RenderConfig = field(default_factory=RenderConfig)
    post_process: PostProcessConfig = field(default_factory=PostProcessConfig)
    SMPL: SMPLConfig = field(default_factory=SMPLConfig)
    MODEL: ModelConfig = field(default_factory=ModelConfig)
    EXTRA: ExtraConfig = field(default_factory=ExtraConfig)

    # tmp configs
    hmr_type: str = "hmr2018"

    # hydra configs
    hydra: Dict = field(default_factory = lambda: dict(
                            mode=hydra.types.RunMode.RUN,
                            run=dict(dir="${video.output_dir}"),
                        )
                    )
