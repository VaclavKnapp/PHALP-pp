"""SambaMOTR (Segu et al., ICLR 2025, arXiv 2410.01806): end-to-end tracking-by-propagation, no external detector.

    SAMBAMOTR_ROOT=<sambamotr checkout> SAMBAMOTR_PYTHON=<venv>/bin/python \
        python -m baselines.run_sambamotr --source <mp4 | image dir> --out <run dir> [--start-frame s] [--end-frame e] [--variant dab|def]

Code: github.com/mattiasegu/sambamotr @ f1c139a6 (MIT), with the CUDA op build fix listed in baselines/README.md.
Checkpoints (published, DanceTrack train; Hugging Face repo mattiasegu/sambamotr), expected under <SAMBAMOTR_ROOT>/weights/:
  * --variant dab (default): dancetrack/dab_detr/sambamotr_dab_dancetrack.pth (DAB-Deformable-DETR R50; DanceTrack test HOTA 69.0)
  * --variant def: dancetrack/def_detr/sambamotr_dancetrack.pth (Deformable-DETR R50; HOTA 67.2)
Hyper-parameters = the official submit path with the variant's yaml: DET / TRACK / RESULT score threshold 0.5, MISS_TOLERANCE
50 (dab) / 45 (def), no motion model, area > 100 px, short side 800 (long <= 1536), RGB, TF32 off.
Frames are streamed.  SambaMOTR ids are 0-based and are written as id + 1.
"""
import os
import time

from ._common import add_repo, contract_args, detr_preprocess, env_path, frame_iter, maybe_reexec, prefetch, write_results

VARIANTS = {   # variant: (config relative to the checkout, checkpoint relative to the checkout)
    "dab": ("configs/sambamotr/dancetrack/dab_detr/train_residual_masking_sync_longer.yaml", "weights/dancetrack/dab_detr/sambamotr_dab_dancetrack.pth"),
    "def": ("configs/sambamotr/dancetrack/def_detr/train_residual_masking_sync_longer.yaml", "weights/dancetrack/def_detr/sambamotr_dancetrack.pth"),
}


def main(argv=None):
    maybe_reexec("run_sambamotr", "SAMBAMOTR_PYTHON", {"TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD": "1"})
    ap = contract_args(__doc__)
    ap.add_argument("--root", default=env_path("SAMBAMOTR_ROOT", "sambamotr"), help="SambaMOTR checkout ($SAMBAMOTR_ROOT)")
    ap.add_argument("--variant", default="dab", choices=sorted(VARIANTS))
    ap.add_argument("--checkpoint", default=None, help="override the variant's checkpoint path")
    a = ap.parse_args(argv)
    root = add_repo(a.root, "SAMBAMOTR_ROOT")
    cfg_rel, ck_rel = VARIANTS[a.variant]
    ckpt = a.checkpoint or os.path.join(root, ck_rel)

    import torch
    from models import build_model
    from models.runtime_tracker import RuntimeTracker
    from structures.track_instances import TrackInstances
    from utils.utils import yaml_to_dict
    from utils.nested_tensor import tensor_list_to_nested_tensor
    from utils.box_ops import box_cxcywh_to_xyxy

    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False   # as upstream main.setup_env
    cfg = yaml_to_dict(os.path.join(root, cfg_rel))
    dev = torch.device("cuda"); torch.cuda.set_device(0)
    model = build_model(cfg)
    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(state["model"]); del state
    model.eval()
    use_dab = cfg["USE_DAB"]
    tracker = RuntimeTracker(det_score_thresh=cfg["DET_SCORE_THRESH"], track_score_thresh=cfg["TRACK_SCORE_THRESH"],
                             miss_tolerance=cfg["MISS_TOLERANCE"], use_motion=False,
                             motion_min_length=cfg["MOTION_MIN_LENGTH"], motion_max_length=cfg["MOTION_MAX_LENGTH"],
                             visualize=False, use_dab=use_dab)
    res_th = cfg["RESULT_SCORE_THRESH"]
    qu = model.query_updater
    tracks = [TrackInstances(hidden_dim=model.hidden_dim, num_classes=model.num_classes,
                             state_dim=getattr(qu, "state_dim", 0), expand=getattr(qu, "expand", 0),
                             num_layers=getattr(qu, "num_layers", 0), conv_dim=getattr(qu, "conv_dim", 0),
                             use_dab=use_dab).to(dev)]

    out = {}; n = 0; t0 = time.time()
    with torch.no_grad():
        for key, img in prefetch(frame_iter(a.source, a.start_frame, a.end_frame)):
            ori_h, ori_w = img.shape[:2]
            frame = tensor_list_to_nested_tensor([detr_preprocess(img, dev)]).to(dev)
            res = model(frame=frame, tracks=tracks)
            prev, new = tracker.update(model_outputs=res, tracks=tracks)
            tracks = model.postprocess_single_frame(prev, new, None, intervals=[1])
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
            out[key] = {"tracked_ids": tids, "tracked_bbox": bxs, "frame_path": key}; n += 1
            if n % 1000 == 0:
                print(f"[sambamotr] {n} frames, {(time.time() - t0) / n:.3f} s/frame, live tracks {len(tracks[0])}", flush=True)
    write_results(a.out, a.source, out, f"sambamotr[{a.variant}]", t0)


if __name__ == "__main__":
    main()
