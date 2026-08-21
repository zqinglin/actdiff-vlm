from importlib import import_module

__all__ = ["BlackboxAgent", "DiffingMethodAgent"]


_LAZY_IMPORTS = {
    "BlackboxAgent": "diffing.utils.agents.blackbox_agent",
    "DiffingMethodAgent": "diffing.utils.agents.diffing_method_agent",
}


def __getattr__(name: str):
    if name not in _LAZY_IMPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = import_module(_LAZY_IMPORTS[name])
    return getattr(module, name)
