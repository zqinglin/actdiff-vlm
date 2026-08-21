"""
Diffing module for analyzing differences between base and finetuned models.
"""

from importlib import import_module

__all__ = ["methods", "evaluators"]


def __getattr__(name: str):
    if name in __all__:
        return import_module(f"{__name__}.{name}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
