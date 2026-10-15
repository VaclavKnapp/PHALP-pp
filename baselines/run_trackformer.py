"""TrackFormer (Meinhardt et al., CVPR 2022, "TrackFormer: Multi-Object Tracking with Transformers").

    TRACKFORMER_ROOT=<trackformer checkout> TRACKFORMER_PYTHON=<venv>/bin/python \
        python -m baselines.run_trackformer --source <mp4 | image dir> --out <run dir> [--start-frame s] [--end-frame e]

Code: github.com/timmeinhardt/trackformer @ e468bf15 (Apache-2.0), with the build fixes listed in baselines/README.md (none
changes inference).  Checkpoint (published MOT17 private-detection model, CrowdHuman pre-training + CrowdHuman/MOT17 fine-tuning;
MOT17 test MOTA 74.1 / IDF1 68.0): <TRACKFORMER_ROOT>/models/mot17_crowdhuman_deformable_multi_frame/checkpoint_epoch_40.pth
from https://vision.in.tum.de/webshare/u/meinhard/trackformer_models_v1.zip.
Hyper-parameters = the published ``python src/track.py with reid`` (identical to the track_epoch_40/track.yaml shipped with
the checkpoint): detection / track / reid score 0.4, detection / track NMS 0.9, inactive_patience 5, reid_sim_threshold 0,
no public detections, no interpolation, seed 666 + cudnn.deterministic.  Input = the checkpoint's img_transform (PIL, short side
800, long <= 1333, RGB, ImageNet norm).  Boxes are written unclipped (overflow_boxes=True, as in the official result files).
The tracker's per-track histories (only their last element is ever read) are trimmed every frame, so memory stays constant.
TrackFormer ids are 0-based and are written as id + 1.
"""
import os
import time

from ._common import add_repo, contract_args, env_path, frame_iter, maybe_reexec, prefetch, write_results

TRACKER_CFG = dict(public_detections=False, detection_obj_score_thresh=0.4, track_obj_score_thresh=0.4,
                   detection_nms_thresh=0.9, track_nms_thresh=0.9, steps_termination=1, prev_frame_dist=1,
                   inactive_patience=5, reid_sim_threshold=0.0, reid_sim_only=False, reid_score_thresh=0.4,
                   reid_greedy_matching=False)
SEED = 666


def main(argv=None):
    maybe_reexec("run_trackformer", "TRACKFORMER_PYTHON")
    ap = contract_args(__doc__)
    ap.add_argument("--root", default=env_path("TRACKFORMER_ROOT", "trackformer"), help="TrackFormer checkout ($TRACKFORMER_ROOT)")
    ap.add_argument("--checkpoint", default=None, help="default: <root>/models/mot17_crowdhuman_deformable_multi_frame/checkpoint_epoch_40.pth")
    a = ap.parse_args(argv)
    root = os.path.abspath(a.root)
    add_repo(root, "TRACKFORMER_ROOT", "src")
    ckpt = a.checkpoint or os.path.join(root, "models", "mot17_crowdhuman_deformable_multi_frame", "checkpoint_epoch_40.pth")

    from collections import deque
    import numpy as np, torch, yaml
    from trackformer.models import build_model
    from trackformer.models.tracker import Tracker
    from trackformer.util.misc import nested_dict_to_namespace
    from trackformer.datasets.coco import make_coco_transforms
    from trackformer.datasets.transforms import Compose

    torch.manual_seed(SEED); torch.cuda.manual_seed(SEED); np.random.seed(SEED)       # as src/track.py
    torch.backends.cudnn.deterministic = True
    torch.cuda.set_device(0)
    with open(os.path.join(os.path.dirname(ckpt), "config.yaml")) as f:
        margs = nested_dict_to_namespace(yaml.unsafe_load(f))
    margs.device = "cuda"
    model, _, post = build_model(margs)
    state = torch.load(ckpt, map_location="cpu", weights_only=False)["model"]
    state = {k.replace("detr.", ""): v for k, v in state.items() if "track_encoding" not in k}
    model.load_state_dict(state); del state
    model.cuda().eval()
    if hasattr(model, "tracking"):
        model.tracking()
    transform = Compose(make_coco_transforms("val", margs.img_transform, overflow_boxes=True))
    tracker = Tracker(model, post, TRACKER_CFG, False, None, False)
    tracker.reset()

    def blobs(gen):
        """Same blob as DemoSequence.__getitem__ + DataLoader collation (batch dim 1)."""
        for key, img in gen:
            w0, h0 = img.size
            t, _ = transform(img)
            yield key, {"img": t.unsqueeze(0), "dets": [torch.tensor([])],
                        "orig_size": torch.as_tensor([[h0, w0]]), "size": torch.as_tensor([[t.shape[1], t.shape[2]]])}

    out = {}; n = 0; t0 = time.time()
    with torch.no_grad():
        for key, blob in prefetch(blobs(frame_iter(a.source, a.start_frame, a.end_frame, pil=True))):
            fi = tracker.frame_index
            tracker.step(blob)
            tids, bxs = [], []
            for tid in sorted(tracker.results):
                r = tracker.results[tid].get(fi)
                if r is None:
                    continue
                x1, y1, x2, y2 = [float(v) for v in r["bbox"]]
                tids.append(int(tid) + 1); bxs.append([x1, y1, x2 - x1, y2 - y1])
            tracker.results = {}                       # constant memory: only the last element of these histories is ever read
            for t in tracker.tracks + tracker.inactive_tracks:
                if len(t.hs_embed) > 1:
                    t.hs_embed = t.hs_embed[-1:]
                if len(t.last_pos) > 1:
                    t.last_pos = deque([t.last_pos[-1]])
            out[key] = {"tracked_ids": tids, "tracked_bbox": bxs}; n += 1
            if n % 1000 == 0:
                print(f"[trackformer] {n} frames, {(time.time() - t0) / n:.3f} s/frame, active {len(tracker.tracks)}", flush=True)
    write_results(a.out, a.source, out, "trackformer", t0, f", reids {tracker.num_reids}")


if __name__ == "__main__":
    main()
