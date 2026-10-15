"""MOTIP, "Multiple Object Tracking as ID Prediction" (Gao et al., CVPR 2025).

    MOTIP_ROOT=<MOTIP checkout> MOTIP_PYTHON=<venv>/bin/python \
        python -m baselines.run_motip --source <mp4 | image dir> --out <run dir> [--start-frame s] [--end-frame e] \
        [--checkpoint dancetrack|sportsmot|bft|<path.pth>]

Code: github.com/MCG-NJU/MOTIP @ ffc0e905 (Apache-2.0), with the CUDA op build fix listed in baselines/README.md.  The adapter runs
MOTIP's own online ``RuntimeTracker`` frame by frame with the published inference defaults of the matching config
(r50_deformable_detr_motip_<dataset>.yaml: FP32, shorter side 800 / longer <= 1440, object-max assignment, MISS_TOLERANCE 30,
DET_THRESH 0.3, NEWBORN_THRESH 0.6, ID_THRESH 0.2, ID vocabulary 50; TF32 off as upstream).
Checkpoint (default ``dancetrack``): <MOTIP_ROOT>/weights/r50_deformable_detr_motip_dancetrack.pth, trained on DanceTrack train only
(DanceTrack test HOTA 69.6), https://github.com/MCG-NJU/MOTIP/releases/download/v0.1/r50_deformable_detr_motip_dancetrack.pth
(``sportsmot``: .../v0.1/r50_deformable_detr_motip_sportsmot.pth).  A custom .pth uses the DanceTrack config.
MOTIP's 0-based ids are written as id + 1.  The model is single-class (person).
"""
import os
import time

from ._common import add_repo, contract_args, env_path, frame_iter, maybe_reexec, prefetch, write_results

CHECKPOINTS = {
    "dancetrack": ("weights/r50_deformable_detr_motip_dancetrack.pth", "configs/r50_deformable_detr_motip_dancetrack.yaml"),
    "sportsmot": ("weights/r50_deformable_detr_motip_sportsmot.pth", "configs/r50_deformable_detr_motip_sportsmot.yaml"),
    "bft": ("weights/r50_deformable_detr_motip_bft.pth", "configs/r50_deformable_detr_motip_bft.yaml"),
}


def main(argv=None):
    maybe_reexec("run_motip", "MOTIP_PYTHON")
    ap = contract_args(__doc__)
    ap.add_argument("--root", default=env_path("MOTIP_ROOT", "MOTIP"), help="MOTIP checkout ($MOTIP_ROOT)")
    ap.add_argument("--checkpoint", default="dancetrack", help="dancetrack (default) | sportsmot | bft | path to a .pth (DanceTrack config)")
    a = ap.parse_args(argv)
    root = add_repo(a.root, "MOTIP_ROOT")

    import torch
    from torchvision.transforms import v2
    from utils.misc import yaml_to_dict, distributed_device
    from utils.nested_tensor import nested_tensor_from_tensor_list
    from models.motip import build as build_motip
    from models.misc import load_checkpoint
    from models.runtime_tracker import RuntimeTracker

    torch.backends.cuda.matmul.allow_tf32 = False          # as in MOTIP's submit_and_evaluate.py
    torch.backends.cudnn.allow_tf32 = False
    ck, cfg_path = CHECKPOINTS.get(a.checkpoint, (a.checkpoint, CHECKPOINTS["dancetrack"][1]))
    ck = ck if os.path.isabs(ck) else os.path.join(root, ck)
    cfg = yaml_to_dict(os.path.join(root, cfg_path))
    assert not cfg.get("SUPER_CONFIG_PATH"), "super configs not supported"
    model, _ = build_motip(config=cfg)
    load_checkpoint(model, path=ck)
    model = model.to(distributed_device()).eval()
    dtype = {"FP32": torch.float32, "FP16": torch.float16}[cfg.get("INFERENCE_DTYPE", "FP32")]
    # SeqDataset preprocessing (data/seq_dataset.py); max_shorter=800 is the default of submit_and_evaluate_one_model
    tf = v2.Compose([v2.Resize(size=800, max_size=cfg["INFERENCE_MAX_LONGER"]), v2.ToImage(),
                     v2.ToDtype(torch.float32, scale=True), v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])
    sd = cfg.get("SIZE_DIVISIBILITY", 0)

    def prepared(gen):
        for key, im in gen:
            x = tf(im)
            yield key, (im.height, im.width), nested_tensor_from_tensor_list([x.to(dtype) if dtype != torch.float32 else x], sd)

    out, tracker, hw0, n = {}, None, None, 0
    t0 = time.time()
    with torch.no_grad():
        for key, hw, image in prefetch(prepared(frame_iter(a.source, a.start_frame, a.end_frame, pil=True))):
            if tracker is None:
                hw0 = hw
                tracker = RuntimeTracker(
                    model=model, sequence_hw=hw0, use_sigmoid=cfg.get("USE_FOCAL_LOSS", False),
                    assignment_protocol=cfg.get("ASSIGNMENT_PROTOCOL", "hungarian"), miss_tolerance=cfg["MISS_TOLERANCE"],
                    det_thresh=cfg["DET_THRESH"], newborn_thresh=cfg["NEWBORN_THRESH"], id_thresh=cfg["ID_THRESH"],
                    area_thresh=cfg.get("AREA_THRESH", 0),
                    only_detr=cfg["INFERENCE_ONLY_DETR"] if cfg.get("INFERENCE_ONLY_DETR") is not None else cfg["ONLY_DETR"],
                    dtype=dtype)
            elif hw != hw0:
                raise RuntimeError(f"frame {key} has size {hw}, expected {hw0} (MOTIP de-normalises boxes with one sequence size)")
            image.tensors = image.tensors.cuda(non_blocking=True); image.mask = image.mask.cuda(non_blocking=True)
            tracker.update(image=image)
            r = tracker.get_track_results()
            out[key] = {"tracked_ids": [int(i) + 1 for i in r["id"].tolist()], "tracked_bbox": r["bbox"].float().cpu().tolist()}   # xywh px
            n += 1
            if n % 1000 == 0:
                print(f"[motip] {n} frames, {(time.time() - t0) / n:.3f} s/frame", flush=True)
    write_results(a.out, a.source, out, f"motip[{os.path.basename(ck)}]", t0)


if __name__ == "__main__":
    main()
