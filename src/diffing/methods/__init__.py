"""
Diffing methods for comparing models.
"""

from importlib import import_module

__all__ = [
    "KLDivergenceDiffingMethod",
    "ActivationAnalysisDiffingMethod",
    "CrosscoderDiffingMethod",
    "SAEDifferenceMethod",
    "VLMActDiffLens",
]


_LAZY_IMPORTS = {
    "KLDivergenceDiffingMethod": "diffing.methods.kl",
    "ActivationAnalysisDiffingMethod": "diffing.methods.activation_analysis",
    "CrosscoderDiffingMethod": "diffing.methods.crosscoder",
    "SAEDifferenceMethod": "diffing.methods.sae_difference",
    "VLMActDiffLens": "diffing.methods.vlm_activation_difference_lens",
}


def __getattr__(name: str):
    if name not in _LAZY_IMPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = import_module(_LAZY_IMPORTS[name])
    return getattr(module, name)
