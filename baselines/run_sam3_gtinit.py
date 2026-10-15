"""SAM 3 ground-truth-initialised video segmentation ("oracle-initialised VOS") reference row.

    SAM3_ROOT=<sam3 checkout> SAM3_CKPT=<sam3.pt> SAM_PYTHON=<venv>/bin/python \
        python -m baselines.run_sam3_gtinit --source <mp4 | image dir> --out <run dir> [--start-frame s] [--end-frame e] \
        --gt <gt pkl> [--no-offload-state]

NOT a comparable tracker: it uses the ground truth at initialisation (same protocol as run_sam21_gtinit).
Code: github.com/facebookresearch/sam3 @ 0570b3a (SAM License, Meta; not an OSI licence).  Checkpoint: ``sam3.pt`` from the
GATED Hugging Face repo facebook/sam3 (request access, accept the SAM License, then download it yourself; it is never
downloaded by this adapter).  Model = the SAM 3 *tracker* (SAM 2-style promptable memory tracker, 1008 px) with the SAM 3
perception-encoder backbone, built as in the official example "SAM 3 for the SAM 2 video task":
    sam3_model = build_sam3_video_model(checkpoint); predictor = sam3_model.tracker; predictor.backbone = sam3_model.detector.backbone
with the builder's defaults (num_maskmem 7, max_obj_ptrs_in_encoder 16, max_cond_frames_in_attn 4, memory selection on with
mf_threshold 0.01), bf16 autocast + TF32.  The open-vocabulary detector, text encoder and heads are not used and are freed.

Multi-object handling: this tracker class batches the objects of one inference state and does not accept new objects once
tracking started.  As in SAM 3's own dense video model ("batch objects that first appear on the same frame together"), every
group of identities that first appears on the same frame gets its own inference state; all states share one backbone
feature cache (the backbone runs once per frame) and advance by one official ``propagate_in_video(..., max_frame_num_to_track=0)``
step per frame.
Streaming / bounded memory: one frame decoded at a time; after every frame each state keeps the non-conditioning outputs of
the last 16 frames plus the 15 most recent frames with ``eff_iou_score > mf_threshold`` (the only ones memory selection can
still pick) and every prompt frame.  ``frame_filter`` is replaced by an exactly equivalent version that iterates over the
stored frames instead of scanning range(t - 1, 0, -1) (O(video length) per frame).  Pruned and unpruned runs give
bit-identical outputs.
"""
import time
import types

from ._common import add_repo, env_path, frame_iter, maybe_reexec, prefetch
from ._sam import HUGE_NUM_FRAMES, clip_box, load_gt, make_preprocess, mapped, mask_boxes, rss_gib, sam_args, write_out


def frame_filter_fast(self, output_dict, track_in_reverse, frame_idx, num_frames, r):
    """Equivalent of Sam3TrackerBase.frame_filter for forward tracking with stride 1, iterating stored keys only."""
    if track_in_reverse or r != 1:
        return type(self).frame_filter(self, output_dict, track_in_reverse, frame_idx, num_frames, r)
    if frame_idx == 0:
        return []
    max_num = min(num_frames, self.max_obj_ptrs_in_encoder)
    nc = output_dict["non_cond_frame_outputs"]
    valid = []
    for i in sorted((k for k in nc if 0 < k < frame_idx), reverse=True):   # original: range(frame_idx-1, 0, -1)
        if "eff_iou_score" not in nc[i]:
            continue
        if nc[i]["eff_iou_score"] > self.mf_threshold:
            valid.insert(0, i)
        if len(valid) >= max_num - 1:
            break
    if frame_idx - 1 not in valid:
        valid.append(frame_idx - 1)
    return valid


def prune_state(st, t, keep_recent, keep_valid, thr):
    nc = st["output_dict"]["non_cond_frame_outputs"]
    keys = sorted(nc)
    valid = [k for k in keys if k > 0 and "eff_iou_score" in nc[k] and float(nc[k]["eff_iou_score"]) > thr]
    keep = set(valid[-keep_valid:]) | {k for k in keys if k >= t - keep_recent}
    for k in [k for k in keys if k not in keep]:
        del nc[k]
        for od in st["output_dict_per_obj"].values():
            od["non_cond_frame_outputs"].pop(k, None)
    for k in [k for k in st["frames_already_tracked"] if k < t - keep_recent]:
        del st["frames_already_tracked"][k]


def main(argv=None):
    maybe_reexec("run_sam3_gtinit", "SAM_PYTHON", {"TQDM_DISABLE": "1"})
    ap = sam_args(__doc__)
    ap.add_argument("--root", default=env_path("SAM3_ROOT", "sam3"), help="sam3 checkout ($SAM3_ROOT)")
    ap.add_argument("--checkpoint", default=env_path("SAM3_CKPT", "sam3", "sam3.pt"), help="sam3.pt ($SAM3_CKPT)")
    a = ap.parse_args(argv)
    add_repo(a.root, "SAM3_ROOT")

    import torch
    from sam3.model_builder import build_sam3_video_model

    torch.cuda.set_device(0)
    if torch.cuda.get_device_properties(0).major >= 8:
        torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    sam3_model = build_sam3_video_model(checkpoint_path=a.checkpoint, load_from_HF=False, device="cuda")
    predictor = sam3_model.tracker
    predictor.backbone = sam3_model.detector.backbone
    det = sam3_model.detector                     # the detector's DETR transformer / heads / text encoder are unused here: free them
    for name in ("transformer", "segmentation_head", "dot_prod_scoring", "input_geometry_encoder"):
        if hasattr(det, name):
            setattr(det, name, None)
    if getattr(det.backbone, "language_backbone", None) is not None:
        det.backbone.language_backbone = None
    torch.cuda.empty_cache()
    predictor.eval()
    predictor.frame_filter = types.MethodType(frame_filter_fast, predictor)
    S = predictor.image_size
    keep_recent = max(predictor.num_maskmem, predictor.max_obj_ptrs_in_encoder)   # 16
    keep_valid = predictor.max_obj_ptrs_in_encoder - 1                            # 15
    assert predictor.memory_temporal_stride_for_eval == 1

    gt, id_off = load_gt(a.gt)
    pre = make_preprocess(S, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    shared_cache = {}          # one backbone-feature cache shared by all inference states (never re-assigned)
    states = []; started = set(); out = {}; n = 0
    t0 = time.time()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for t, (key, img, H, W) in enumerate(prefetch(mapped(frame_iter(a.source, a.start_frame, a.end_frame), pre))):
            new = [(gid, clip_box(b, W, H)) for gid, b in gt.get(key, []) if gid not in started]
            new = [(gid, b) for gid, b in new if b is not None]
            if new or states:
                image = img.cuda(non_blocking=True).float().unsqueeze(0)
                shared_cache.clear()
                shared_cache[t] = (image, predictor.forward_image(image))
            if new:
                st = predictor.init_state(video_height=H, video_width=W, num_frames=HUGE_NUM_FRAMES,
                                          cached_features=shared_cache, offload_state_to_cpu=not a.no_offload_state)
                for gid, b in new:
                    rel = torch.tensor([b[0] / W, b[1] / H, b[2] / W, b[3] / H], dtype=torch.float32)
                    predictor.add_new_points_or_box(st, frame_idx=t, obj_id=gid + id_off, box=rel, rel_coordinates=True)
                    started.add(gid)
                predictor.propagate_in_video_preflight(st, run_mem_encoder=True)
                states.append(st)
            tids, bxs = [], []
            for st in states:
                outs = list(predictor.propagate_in_video(st, start_frame_idx=t, max_frame_num_to_track=0, reverse=False, tqdm_disable=True))
                assert len(outs) == 1 and outs[0][0] == t
                _, obj_ids, _, vmasks, _ = outs[0]
                ne, boxes = mask_boxes(vmasks)
                for oid, ok, bb in zip(obj_ids, ne, boxes):
                    if ok:
                        tids.append(int(oid)); bxs.append(bb)
                if not a.no_prune:
                    prune_state(st, t, keep_recent, keep_valid, predictor.mf_threshold)
            out[key] = {"tracked_ids": tids, "tracked_bbox": bxs}; n += 1
            if n % 1000 == 0:
                print(f"[sam3_gtinit] {n} frames, {(time.time() - t0) / n:.3f} s/frame, objects {len(started)} in {len(states)} states, "
                      f"peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB, cur {torch.cuda.memory_allocated() / 2**30:.2f} GiB, "
                      f"max RSS {rss_gib():.2f} GiB", flush=True)
    write_out(a, out, t0, "sam3_gtinit")


if __name__ == "__main__":
    main()
