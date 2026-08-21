"""
Pipeline module for the diffing game framework.
"""

from importlib import import_module

__all__ = ["Pipeline", "PreprocessingPipeline", "DiffingPipeline"]


_LAZY_IMPORTS = {
    "Pipeline": "diffing.pipeline.pipeline",
    "PreprocessingPipeline": "diffing.pipeline.preprocessing",
    "DiffingPipeline": "diffing.pipeline.diffing_pipeline",
}


def __getattr__(name: str):
    if name not in _LAZY_IMPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = import_module(_LAZY_IMPORTS[name])
    return getattr(module, name)
