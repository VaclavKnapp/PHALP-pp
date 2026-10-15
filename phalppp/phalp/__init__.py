
def get_tracker(cfg):
    """Get the tracker object from the config."""
    if cfg.base_tracker == "PHALP":
        from phalppp.phalp.trackers.PHALP import PHALP
        return PHALP(cfg)
    if cfg.base_tracker == "PHALPPlus":
        from phalppp.phalp.trackers.PHALPPlus import PHALPPlus
        return PHALPPlus(cfg)
    raise ValueError(f"Unknown tracker {cfg.base_tracker!r}; expected 'PHALP' or 'PHALPPlus'")
