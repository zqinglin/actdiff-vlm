"""
Utility functions and helpers shared across the project.
"""

from importlib import import_module

__all__ = [
    "get_layer_indices",
    "ModelConfig",
    "DatasetConfig",
    "get_model_configurations",
    "get_dataset_configurations",
    "load_model",
    "load_model_from_config",
    "get_ft_model_id",
]


_LAZY_IMPORTS = {
    "get_layer_indices": "diffing.utils.activations",
    "ModelConfig": "diffing.utils.configs",
    "DatasetConfig": "diffing.utils.configs",
    "get_model_configurations": "diffing.utils.configs",
    "get_dataset_configurations": "diffing.utils.configs",
    "load_model": "diffing.utils.model",
    "load_model_from_config": "diffing.utils.model",
    "get_ft_model_id": "diffing.utils.model",
}


def __getattr__(name: str):
    if name not in _LAZY_IMPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = import_module(_LAZY_IMPORTS[name])
    return getattr(module, name)
