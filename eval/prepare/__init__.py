"""Dataset preparation for the paper benchmarks: every script writes PHALP-format GT pkls (and clips) under $PHALPPP_DATA.

GT pkl format: ``{frame_basename: {"gt_bbox": (N, 4) float32 xywh, "extra_data": {"gt_track_id": [int], "gt_class": [],
"ignore_regions": [[x, y, w, h], ...] (optional)}}}`` with frame names ``%06d.jpg`` from 1 for videos (PHALP's frame dump naming)
or the image file names for image folders.
"""
