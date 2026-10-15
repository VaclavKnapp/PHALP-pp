"""SAM 2.1 ground-truth-initialised video segmentation ("oracle-initialised VOS") reference row.

    SAM2_ROOT=<sam2 checkout> SAM_PYTHON=<venv>/bin/python \
        python -m baselines.run_sam21_gtinit --source <mp4 | image dir> --out <run dir> [--start-frame s] [--end-frame e] \
        --gt <gt pkl> [--checkpoint <pt>] [--no-offload-state]

NOT a comparable tracker: it uses the ground truth at initialisation.  It measures how far state-of-the-art mask propagation
gets from a perfect start.
Code: github.com/facebookresearch/sam2 @ 2b90b9f (Apache-2.0), installed in the SAM environment.  Checkpoint: sam2.1_hiera_large.pt
(https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt; Apache-2.0; trained by Meta on SA-1B + SA-V, no
MOT data), config configs/sam2.1/sam2.1_hiera_l.yaml through the official ``build_sam2_video_predictor`` (its defaults: 1024 px,
num_maskmem 7, max_obj_ptrs_in_encoder 16, fill_hole_area 8).  bf16 autocast + TF32 as in the official video notebook.
The official ``SAM2VideoPredictor`` infers every object independently and supports adding objects after tracking started.

Protocol:
  * for every GT identity, at the FIRST processed frame where it appears with a valid box, its GT box (clipped to the image)
    is added as a box prompt for a new object.  It is never re-prompted (not after exits, occlusions or shot cuts).
  * all objects are propagated forward online, one official ``propagate_in_video(state, start_frame_idx=t,
    max_frame_num_to_track=0)`` step per frame (no look-ahead, no reverse pass).
  * output per frame: the tight box of every non-empty mask (logits > 0), id = GT id (shifted by 1 - min_id when the GT
    uses ids <= 0, e.g. DanceTrack, because the contract needs positive ids).
  * the boxes follow whatever region was prompted (on Hannah: faces / upper bodies; that benchmark is scored with
    ground-truth-inside-prediction matching).
Streaming / bounded memory: frames are decoded one at a time; the predictor's ``images`` is a lazy sequence holding only the
current frame; after every frame the memory bank is pruned to what the model can still read (non-conditioning outputs older
than max(num_maskmem, max_obj_ptrs_in_encoder) = 16 frames are dropped; the prompt frame of each object is kept); state tensors
are offloaded to CPU by default.  Pruned and unpruned runs give bit-identical outputs.
"""
import os
import time

from ._common import add_repo, env_path, frame_iter, maybe_reexec, prefetch
from ._sam import HUGE_NUM_FRAMES, clip_box, load_gt, make_preprocess, mapped, mask_boxes, rss_gib, sam_args, write_out


class LazyFrames:
    """Stand-in for the predictor's ``images``: holds only the current frame."""

    def __init__(self, n):
        self.n = n; self.cur = {}

    def set(self, idx, t):
        self.cur = {idx: t}

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        if idx not in self.cur:
            raise IndexError(f"frame {idx} is not the current streaming frame {list(self.cur)}")
        return self.cur[idx]


def main(argv=None):
    maybe_reexec("run_sam21_gtinit", "SAM_PYTHON", {"TQDM_DISABLE": "1"})
    ap = sam_args(__doc__)
    ap.add_argument("--root", default=env_path("SAM2_ROOT", "sam2"), help="sam2 checkout ($SAM2_ROOT)")
    ap.add_argument("--checkpoint", default=None, help="default: <root>/checkpoints/sam2.1_hiera_large.pt")
    ap.add_argument("--model-config", default="configs/sam2.1/sam2.1_hiera_l.yaml")
    a = ap.parse_args(argv)
    root = add_repo(a.root, "SAM2_ROOT")
    ckpt = a.checkpoint or os.path.join(root, "checkpoints", "sam2.1_hiera_large.pt")

    import torch
    import sam2.sam2_video_predictor as svp
    from sam2.build_sam import build_sam2_video_predictor
    svp.tqdm = lambda it, **kw: it                  # one propagation step per frame: silence the per-call progress bar

    torch.cuda.set_device(0)
    if torch.cuda.get_device_properties(0).major >= 8:
        torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    predictor = build_sam2_video_predictor(a.model_config, ckpt, device="cuda")
    S = predictor.image_size
    keep = max(predictor.num_maskmem, predictor.max_obj_ptrs_in_encoder)   # 16
    assert predictor.memory_temporal_stride_for_eval == 1

    gt, id_off = load_gt(a.gt)
    frames = LazyFrames(HUGE_NUM_FRAMES)
    pre = make_preprocess(S, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
    state = None; started = set(); out = {}; n = 0
    t0 = time.time()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for t, (key, img, H, W) in enumerate(prefetch(mapped(frame_iter(a.source, a.start_frame, a.end_frame), pre))):
            frames.set(t, img)
            new = [(gid, clip_box(b, W, H)) for gid, b in gt.get(key, []) if gid not in started]
            new = [(gid, b) for gid, b in new if b is not None]
            if new and state is None:
                svp.load_video_frames = lambda **kw: (frames, H, W)
                frames.set(0, img)                  # init_state warms up the backbone on index 0
                state = predictor.init_state(video_path=None, offload_video_to_cpu=True,
                                             offload_state_to_cpu=not a.no_offload_state)
                state["cached_features"] = {}       # drop that warm-up entry (it is frame t, not 0)
                frames.set(t, img)
            for gid, b in new:
                predictor.add_new_points_or_box(state, frame_idx=t, obj_id=gid + id_off, box=torch.tensor(b, dtype=torch.float32))
                started.add(gid)
            tids, bxs = [], []
            if state is not None:
                fidx, obj_ids, vmasks = next(predictor.propagate_in_video(state, start_frame_idx=t, max_frame_num_to_track=0))
                assert fidx == t
                ne, boxes = mask_boxes(vmasks)
                for oid, ok, bb in zip(obj_ids, ne, boxes):
                    if ok:
                        tids.append(int(oid)); bxs.append(bb)
                for oi, od in ([] if a.no_prune else state["output_dict_per_obj"].items()):   # prune to the model's window
                    nc = od["non_cond_frame_outputs"]
                    for k in [k for k in nc if k < t - keep]:
                        del nc[k]
                    ft = state["frames_tracked_per_obj"][oi]
                    for k in [k for k in ft if k < t - keep]:
                        del ft[k]
            out[key] = {"tracked_ids": tids, "tracked_bbox": bxs}; n += 1
            if n % 1000 == 0:
                print(f"[sam21_gtinit] {n} frames, {(time.time() - t0) / n:.3f} s/frame, objects {len(started)}, "
                      f"peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB, cur {torch.cuda.memory_allocated() / 2**30:.2f} GiB, "
                      f"max RSS {rss_gib():.2f} GiB", flush=True)
    write_out(a, out, t0, "sam21_gtinit")


if __name__ == "__main__":
    main()
