"""Programmatic entry point: build the configuration and run the tracker on one video / image folder.

    from phalppp.run import load_config, run_tracker
    cfg = load_config("configs/phalppp.yaml", ["video.source=clip.mp4", "video.output_dir=out"])
    pkl_path = run_tracker(cfg)
"""
from __future__ import annotations

import logging
import os
from typing import Iterable, Optional

from omegaconf import DictConfig, OmegaConf

from phalppp.tracker.config import PHALPPPConfig

DEFAULT_CONFIG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configs", "phalppp.yaml")
log = logging.getLogger("phalppp")


def load_config(config_path: Optional[str] = DEFAULT_CONFIG, overrides: Iterable[str] = ()) -> DictConfig:
    """Typed config = defaults (PHALPPPConfig) <- YAML file <- ``key=value`` overrides (same syntax as the YAML keys)."""
    cfg = OmegaConf.structured(PHALPPPConfig)
    if config_path:
        cfg = OmegaConf.merge(cfg, OmegaConf.load(config_path))
    overrides = [o for o in overrides if o]
    if overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(list(overrides)))
    OmegaConf.set_struct(cfg, True)
    return cfg


def run_tracker(cfg: DictConfig) -> str:
    """Track ``cfg.video.source`` and return the path of the PHALP-format results pkl."""
    os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")     # third-party checkpoints (ultralytics, PHALP) on torch >= 2.6
    from phalppp.tracker.tracker import PHALPPP
    log.info("PHALP++  mode=%s  detector=%s  shots=%s  face=%s/%s  appearance=%s  memory reader=%s",
             cfg.phalp.mode, cfg.detector.name, cfg.shots.name, cfg.face.model_name, cfg.facefix.recognizer,
             cfg.appearance.name, cfg.armem.model or "off")
    out = PHALPPP(cfg).track()
    if isinstance(out, tuple):
        return out[1]
    return os.path.join(cfg.video.output_dir, "results", f"{cfg.track_dataset}_{cfg.video_seq}.pkl")
