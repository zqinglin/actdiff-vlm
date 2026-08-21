"""Inference-time repair: subtract the domain-prior direction from the residual stream.

The paper's causal test adds ``-alpha * direction`` to the assistant hidden states
via a forward hook and measures how much task accuracy is recovered. This module
exposes that as a context manager (:func:`repair`) plus the low-level
:func:`steer` primitive.
"""
from __future__ import annotations

import contextlib
from typing import Callable, Sequence

import torch


def _decoder_layers(model) -> torch.nn.ModuleList:
    """Locate the language-model decoder layer list across VLM families."""
    for path in (
        ("model", "language_model", "layers"),
        ("language_model", "model", "layers"),
        ("model", "layers"),
        ("language_model", "layers"),
    ):
        obj = model
        ok = True
        for attr in path:
            obj = getattr(obj, attr, None)
            if obj is None:
                ok = False
                break
        if ok and obj is not None and len(obj) > 0:
            return obj
    raise ValueError("Could not locate the decoder layer list on this model.")


@contextlib.contextmanager
def steer(
    model,
    additives: dict[int, torch.Tensor],
    *,
    positions: Sequence[int] | Callable[[int], Sequence[int]] | None = None,
):
    """Add a per-layer vector to the residual stream via forward hooks.

    Parameters
    ----------
    additives : {layer_index: vector[D]} added to that layer's output hidden state.
    positions : ``None`` adds to every position (generation steering); a list or a
        ``callable(seq_len) -> positions`` restricts it (e.g. response tokens).
    """
    layers = _decoder_layers(model)
    handles = []

    def _make_hook(vec: torch.Tensor):
        def _hook(_module, _inputs, output):
            is_tuple = isinstance(output, tuple)
            hidden = output[0] if is_tuple else output
            v = vec.to(device=hidden.device, dtype=hidden.dtype)
            if positions is None:
                hidden = hidden + v
            else:
                hidden = hidden.clone()
                pos = positions(hidden.shape[1]) if callable(positions) else positions
                for p in pos:
                    if 0 <= int(p) < hidden.shape[1]:
                        hidden[:, int(p), :] += v
            return (hidden, *output[1:]) if is_tuple else hidden

        return _hook

    try:
        for layer_idx, vec in additives.items():
            handles.append(layers[int(layer_idx)].register_forward_hook(_make_hook(vec)))
        yield
    finally:
        for handle in handles:
            handle.remove()


def repair(
    model,
    trace,
    *,
    alpha: float = 0.6,
    layers: Sequence[int] | None = None,
    condition: str | None = None,
    positions: Sequence[int] | Callable[[int], Sequence[int]] | None = None,
):
    """Context manager that subtracts ``alpha * direction`` while active.

    ::

        with actdiff.repair(model, trace, alpha=0.6):
            out = model.generate(**inputs)

    ``positions=None`` (default) removes the prior at every position, which is the
    right choice for free-form generation; pass response positions to mirror the
    paper's anchor-position ablation.
    """
    layer_list = list(layers) if layers is not None else trace.layers
    additives = {
        int(L): (-float(alpha)) * trace.direction(L, condition=condition, position="mean")
        for L in layer_list
    }
    return steer(model, additives, positions=positions)
