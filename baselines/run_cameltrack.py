"""CAMELTrack (Somers et al. 2025, arXiv 2505.01257, github.com/TrackingLaboratory/CAMELTrack, built on TrackLab).

    CAMELTRACK_ROOT=<CAMELTrack checkout> CAMELTRACK_PYTHON=<venv>/bin/python \
        python -m baselines.run_cameltrack --source <mp4 | image dir> --out <run dir> [--start-frame s] [--end-frame e] \
        [--detector yolo11x|native] [--checkpoint camel_bbox_app_kps_global.ckpt]

Online pipeline, frame by frame: detector -> keypoints -> KPR re-id -> CAMEL association -> tracklet management.
Published checkpoints and repository defaults only (nothing re-trained or tuned), under <CAMELTRACK_ROOT>/pretrained_models/:
* CAMEL association: camel/camel_bbox_app_kps_global.ckpt (HF trackinglaboratory/CAMELTrack), trained jointly on DanceTrack +
  SportsMOT + MOT17 + PoseTrack21; the repository default.  Tracklet management = repository defaults.
* Appearance: KPR reid/kpr_dancetrack_sportsmot_posetrack21_occludedduke_market_split0.pth.tar (HF
  trackinglaboratory/keypoint_promptable_reid), TrackLab modules/reid/kpr.yaml defaults.
* --detector yolo11x (default): YOLO11x-seg person boxes (imgsz 1024, conf 0.3, the same detections as PHALP++ and the other
  baselines) + top-down RTMPose-m body7 keypoints (TrackLab rtmpose_rtmlib.yaml default, onnxruntime).
  --detector native: CAMELTrack's demo pipeline (YOLO11m-pose, TrackLab yolo_ultralytics-pose.yaml, conf 0.4).
Frames are streamed and detections are kept in per-frame DataFrames (TrackLab's own online engine keeps one DataFrame for the
whole video, which does not scale to 30k-frame clips).  Ids = CAMEL tracklet ids; box = that frame's detection box.
``Tracklet.count`` is a class variable: run one clip per process.
"""
import os
import time

from ._common import contract_args, default_yolo, env_path, frame_iter, maybe_reexec, write_results


def build_cfg(a, root, model_dir):
    """Compose the CAMELTrack hydra config (tracklab + cameltrack plugin search paths) with absolute paths."""
    from hydra import compose, initialize_config_module
    from hydra.core.global_hydra import GlobalHydra
    GlobalHydra.instance().clear()
    initialize_config_module(config_module="tracklab.configs", version_base=None)
    return compose(config_name="cameltrack", overrides=[
        f"project_dir={root}", f"model_dir={model_dir}", f"data_dir={root}/data",
        f"modules.track.checkpoint_path={model_dir}/camel/{a.checkpoint}",
        "modules/pose_estimator=rtmpose_rtmlib" if a.detector == "yolo11x" else "modules/pose_estimator=yolo_ultralytics-pose",
    ])


def main(argv=None):
    maybe_reexec("run_cameltrack", "CAMELTRACK_PYTHON", {"PYTHONNOUSERSITE": "1", "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4",
                                                         "OPENBLAS_NUM_THREADS": "4"})
    ap = contract_args(__doc__)
    ap.add_argument("--root", default=env_path("CAMELTRACK_ROOT", "CAMELTrack"), help="CAMELTrack checkout ($CAMELTRACK_ROOT)")
    ap.add_argument("--detector", default="yolo11x", choices=["yolo11x", "native"])
    ap.add_argument("--checkpoint", default="camel_bbox_app_kps_global.ckpt")
    ap.add_argument("--weights", default=None, help="YOLO weights for --detector yolo11x (default: $PHALPPP_CACHE/yolo/yolo11x-seg.pt)")
    ap.add_argument("--imgsz", type=int, default=1024); ap.add_argument("--conf", type=float, default=0.3)
    ap.add_argument("--log-every", type=int, default=500)
    ap.add_argument("--threads", type=int, default=4, help="CPU threads (torch / OpenCV)")
    a = ap.parse_args(argv)
    root = os.path.abspath(a.root); model_dir = os.path.join(root, "pretrained_models")
    if not os.path.isdir(model_dir):
        raise SystemExit(f"{model_dir} not found: set $CAMELTRACK_ROOT (see baselines/README.md)")

    import warnings; warnings.filterwarnings("ignore")
    os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")   # the published KPR / CAMEL checkpoints pickle numpy scalars (torch >= 2.6)
    import cv2, numpy as np, pandas as pd, torch
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    import tracklab.datastruct  # noqa: F401  (registers the pandas .bbox / .keypoints accessors)
    from tracklab.utils.coordinates import ltrb_to_ltwh
    from tracklab.utils.collate import default_collate as reid_collate

    torch.set_num_threads(a.threads); cv2.setNumThreads(a.threads)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    mods = build_cfg(a, root, model_dir).modules
    if a.detector == "native":
        detpose = instantiate(mods.pose_estimator, device=dev, tracking_dataset=None)   # YOLO11m-pose (boxes + keypoints)
        yolo = rtm = None
    else:
        from ultralytics import YOLO
        yolo = YOLO(a.weights or default_yolo())
        rcfg = OmegaConf.to_container(mods.pose_estimator.model, resolve=True)
        local = os.path.join(model_dir, "rtmpose", os.path.basename(rcfg["onnx_model"]).replace(".zip", ".onnx"))
        if os.path.isfile(local):                         # use a pre-downloaded RTMPose model when present
            rcfg["onnx_model"] = local
        rtm = instantiate(rcfg, device=dev, backend="onnxruntime")
        detpose = None
    reid = instantiate(mods.reid, device=dev, tracking_dataset=None)
    track = instantiate(mods.track, device=dev, tracking_dataset=None)
    track.reset()

    out, n, next_id, t0 = {}, 0, 0, time.time()
    for key, bgr in frame_iter(a.source, a.start_frame, a.end_frame):
        i = a.start_frame + n
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)        # TrackLab modules work on RGB
        meta = pd.Series({"id": i, "frame": i, "video_id": 0, "file_path": key}, name=i)
        metas = pd.DataFrame([meta])
        H, W = bgr.shape[:2]
        if detpose is not None:                            # 1) detection (+ keypoints)
            batch = type(detpose).collate_fn([(i, detpose.preprocess(image=rgb, detections=pd.DataFrame(), metadata=meta))])
            detpose.id = next_id
            dl = detpose.process(batch[1], pd.DataFrame(), metas)
            next_id = detpose.id
            dets = pd.DataFrame([s for s in dl]) if len(dl) else pd.DataFrame()
        else:
            r = yolo(bgr, imgsz=a.imgsz, conf=a.conf, classes=[0], verbose=False)[0]
            xyxy = r.boxes.xyxy.cpu().numpy().reshape(-1, 4); conf = r.boxes.conf.cpu().numpy().reshape(-1)
            if len(conf):
                kps, sc = rtm(bgr, xyxy)                      # top-down RTMPose on BGR (as TrackLab's RTMPose wrapper)
                kxyc = np.concatenate([kps, sc[..., None]], -1).astype(np.float32)
                idx = list(range(next_id, next_id + len(conf))); next_id += len(conf)
                dets = pd.DataFrame({"image_id": i, "video_id": 0, "category_id": 1,
                                     "bbox_ltwh": [ltrb_to_ltwh(b, (W, H)) for b in xyxy],
                                     "bbox_conf": conf.astype(np.float32).tolist(),
                                     "keypoints_xyc": list(kxyc), "keypoints_conf": sc.mean(1).tolist()}, index=idx)
            else:
                dets = pd.DataFrame()
        ids, boxes = [], []
        if len(dets):                                      # 2) re-id: all detections of the frame in one batch
            samples = [(idx, reid.preprocess(image=rgb, detection=row, metadata=meta)) for idx, row in dets.iterrows()]
            _, rb = reid_collate(samples)
            rdf = reid.process(rb, dets.loc[list(dets.index)], None)
            for c in rdf.columns:                          # = TrackLab merge_dataframes, without its dtype warnings
                dets[c] = rdf.loc[dets.index, c].tolist()
        # 3) CAMEL association (called every frame, also when empty, so tracklets age correctly)
        if len(dets):
            tb = type(track).collate_fn([(i, track.preprocess(image=rgb, detections=dets.copy(), metadata=meta))])
            res = track.process(tb[1], dets, metas)
        else:
            res = track.process([], pd.DataFrame(columns=["bbox_conf"]), metas)
        if isinstance(res, pd.DataFrame) and len(res):
            for idx, row in res.iterrows():
                l, t, w, h = [float(v) for v in dets.loc[idx, "bbox_ltwh"]]
                ids.append(int(row.track_id)); boxes.append([l, t, w, h])
        out[key] = {"tracked_ids": ids, "tracked_bbox": boxes}
        n += 1
        if a.log_every and n % a.log_every == 0:
            print(f"[cameltrack] {n} frames, {(time.time() - t0) / n:.3f} s/frame", flush=True)
    write_results(a.out, a.source, out, f"cameltrack[{a.detector}, {a.checkpoint}]", t0)


if __name__ == "__main__":
    main()
