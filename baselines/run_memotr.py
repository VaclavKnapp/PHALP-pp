"""MeMOTR (Gao & Wang, ICCV 2023, arXiv 2307.15700): long-term memory-augmented end-to-end transformer tracker, no external detector.

    MEMOTR_ROOT=<MeMOTR checkout> MEMOTR_PYTHON=<venv>/bin/python \
        python -m baselines.run_memotr --source <mp4 | image dir> --out <run dir> [--start-frame s] [--end-frame e]

Code: github.com/MCG-NJU/MeMOTR @ eb7a177b (MIT), with the CUDA op build fixes listed in baselines/README.md.
Checkpoint (published, DanceTrack train, DAB-Deformable-DETR R50; DanceTrack test HOTA 68.5):
  https://drive.google.com/file/d/1_Xh-TDwwDIeacVEywwlYNvyRmhTKB5K2 -> <MEMOTR_ROOT>/outputs/memotr_dancetrack/memotr_dancetrack.pth
  model config = <MEMOTR_ROOT>/outputs/memotr_dancetrack/train/config.yaml (shipped with the repo).
Hyper-parameters = the official submit path (submit_engine.Submitter with the defaults of configs/train_dancetrack.yaml):
DET / TRACK / RESULT score threshold 0.5, MISS_TOLERANCE 30, no motion model, area > 100 px, short side 800 (long <= 1536).
Frames are streamed.  MeMOTR ids are 0-based and are written as id + 1.
"""
import os
import time

from ._common import add_repo, contract_args, detr_preprocess, env_path, frame_iter, maybe_reexec, prefetch, write_results


def main(argv=None):
    maybe_reexec("run_memotr", "MEMOTR_PYTHON")
    ap = contract_args(__doc__)
    ap.add_argument("--root", default=env_path("MEMOTR_ROOT", "MeMOTR"), help="MeMOTR checkout ($MEMOTR_ROOT)")
    ap.add_argument("--checkpoint", default=None, help="default: <root>/outputs/memotr_dancetrack/memotr_dancetrack.pth")
    ap.add_argument("--model-config", default=None, help="default: <root>/outputs/memotr_dancetrack/train/config.yaml")
    a = ap.parse_args(argv)
    root = add_repo(a.root, "MEMOTR_ROOT")
    ckpt = a.checkpoint or os.path.join(root, "outputs", "memotr_dancetrack", "memotr_dancetrack.pth")
    cfg_path = a.model_config or os.path.join(root, "outputs", "memotr_dancetrack", "train", "config.yaml")
    submit_defaults = os.path.join(root, "configs", "train_dancetrack.yaml")     # main.py default --config-path for --mode submit

    import torch
    from models import build_model
    from models.runtime_tracker import RuntimeTracker
    from structures.track_instances import TrackInstances
    from utils.utils import yaml_to_dict
    from utils.nested_tensor import tensor_list_to_nested_tensor
    from utils.box_ops import box_cxcywh_to_xyxy

    cfg = yaml_to_dict(cfg_path); sub = yaml_to_dict(submit_defaults)
    cfg["AVAILABLE_GPUS"] = "0"; cfg["DEVICE"] = "cuda"; cfg["VISUALIZE"] = False
    dev = torch.device("cuda"); torch.cuda.set_device(0)
    model = build_model(cfg)
    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(state["model"]); del state
    model.eval()
    use_dab = cfg["USE_DAB"]
    tracker = RuntimeTracker(det_score_thresh=sub["DET_SCORE_THRESH"], track_score_thresh=sub["TRACK_SCORE_THRESH"],
                             miss_tolerance=sub["MISS_TOLERANCE"], use_motion=sub["USE_MOTION"],
                             motion_min_length=sub["MOTION_MIN_LENGTH"], motion_max_length=sub["MOTION_MAX_LENGTH"],
                             visualize=False, use_dab=use_dab)
    assert not sub["USE_MOTION"]
    res_th = sub["RESULT_SCORE_THRESH"]
    tracks = [TrackInstances(hidden_dim=model.hidden_dim, num_classes=model.num_classes, use_dab=use_dab).to(dev)]

    out = {}; n = 0; t0 = time.time()
    with torch.no_grad():
        for key, img in prefetch(frame_iter(a.source, a.start_frame, a.end_frame)):
            ori_h, ori_w = img.shape[:2]
            frame = tensor_list_to_nested_tensor([detr_preprocess(img, dev)]).to(dev)
            res = model(frame=frame, tracks=tracks)
            prev, new = tracker.update(model_outputs=res, tracks=tracks)
            tracks = model.postprocess_single_frame(prev, new, None)
            r = tracks[0].to(torch.device("cpu"))
            r.area = r.boxes[:, 2] * ori_w * r.boxes[:, 3] * ori_h
            r = r[torch.max(r.scores, dim=-1).values > res_th]
            r = r[r.area > 100]
            boxes = (box_cxcywh_to_xyxy(r.boxes) * torch.as_tensor([ori_w, ori_h, ori_w, ori_h], dtype=torch.float)).tolist()
            tids, bxs = [], []
            for tid, (x1, y1, x2, y2) in zip(r.ids.tolist(), boxes):
                if tid < 0:
                    continue
                tids.append(int(tid) + 1); bxs.append([x1, y1, x2 - x1, y2 - y1])
            out[key] = {"tracked_ids": tids, "tracked_bbox": bxs}; n += 1
            if n % 1000 == 0:
                print(f"[memotr] {n} frames, {(time.time() - t0) / n:.3f} s/frame, live tracks {len(tracks[0])}", flush=True)
    write_results(a.out, a.source, out, "memotr", t0)


if __name__ == "__main__":
    main()
