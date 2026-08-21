"""VLM Activation Difference Lens method."""

from importlib import import_module

__all__ = ["VLMActDiffLens"]


def __getattr__(name: str):
    if name != "VLMActDiffLens":
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = import_module("diffing.methods.vlm_activation_difference_lens.method")
    return getattr(module, name)
