"""Tracker package.

``PHALP`` / ``PHALPPlus`` pull in Detectron2, 4D-Humans, PySceneDetect and
friends at import time.  They are exposed lazily (PEP 562) so that the
light-weight modules in this package -- :mod:`phalp.trackers.memory_bank`
and :mod:`phalp.trackers.face_extractor` -- can be imported (and unit
tested, or used by the offline tuning scripts) without the full inference
stack installed.
"""

import importlib

__all__ = ["PHALP", "PHALPPlus"]

_LAZY = {
    "PHALP": "phalppp.phalp.trackers.PHALP",
    "PHALPPlus": "phalppp.phalp.trackers.PHALPPlus",
}


def __getattr__(name):
    module_name = _LAZY.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = importlib.import_module(module_name)
    value = getattr(module, name)
    globals()[name] = value
    return value
