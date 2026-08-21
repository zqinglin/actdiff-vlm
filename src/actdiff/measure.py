"""Measure the illusion, and the causal dose-response of repairing it.

``sensitivity_gap`` quantifies the illusion of expertise: how much *less* the
finetuned model is disrupted than the base when the image is destroyed.
``dose_response`` sweeps the repair strength and reports the resulting
assistant NLL — the peak-and-collapse curve from the paper.
"""
from __future__ import annotations

from typing import Sequence

import torch
import torch.nn.functional as F

from . import _engine as E
from . import data as D
from .repair import steer


def _assistant_nll(model, example) -> float:
    """Mean cross-entropy over the assistant response tokens."""
    inputs = dict(example.inputs)
    device = E.model_device(model)
    for key, value in list(inputs.items()):
        if isinstance(value, torch.Tensor):
            inputs[key] = value.to(device)
    outputs = model(**inputs, use_cache=False, return_dict=True)
    start = int(example.prefix_len)
    input_ids = inputs["input_ids"]
    logits = outputs.logits.float()
    pred_logits = logits[:, start - 1 : -1, :]
    labels = input_ids[:, start:]
    n = min(int(pred_logits.shape[1]), int(labels.shape[1]))
    pred_logits, labels = pred_logits[:, :n, :], labels[:, :n]
    loss = float(
        F.cross_entropy(
            pred_logits.reshape(-1, pred_logits.shape[-1]),
            labels.reshape(-1),
            reduction="mean",
        ).item()
    )
    del outputs, logits, pred_logits, labels, inputs
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return loss


def _mean_nll(model, prepared) -> float:
    return sum(_assistant_nll(model, ex) for ex in prepared) / len(prepared)


def sensitivity_gap(
    pair,
    samples,
    *,
    clean: str = "real",
    corrupt: str = "blank",
    n_positions: int = 5,
    seed: int = 0,
) -> dict:
    """The image-grounding sensitivity gap (nats).

    ``gap = base_delta - finetuned_delta``, where each ``delta`` is the rise in
    assistant NLL when the image is corrupted. A positive gap means the finetuned
    model is *less* disrupted than the base — the illusion of expertise.
    """
    samples = D.to_samples(samples)

    def prep(cond):
        return D.prepare(D.degrade(samples, cond, seed=seed), pair.processor, n_positions=n_positions)

    clean_ex, corrupt_ex = prep(clean), prep(corrupt)
    base_clean, base_corrupt = _mean_nll(pair.base, clean_ex), _mean_nll(pair.base, corrupt_ex)
    ft_clean, ft_corrupt = _mean_nll(pair.finetuned, clean_ex), _mean_nll(pair.finetuned, corrupt_ex)
    base_delta = base_corrupt - base_clean
    ft_delta = ft_corrupt - ft_clean
    return {
        "gap": base_delta - ft_delta,
        "base_delta": base_delta,
        "finetuned_delta": ft_delta,
        "base_clean": base_clean,
        "base_corrupt": base_corrupt,
        "finetuned_clean": ft_clean,
        "finetuned_corrupt": ft_corrupt,
        "clean": clean,
        "corrupt": corrupt,
        "n": len(samples),
    }


def dose_response(
    pair,
    samples,
    trace,
    *,
    alphas: Sequence[float] = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2),
    layers: Sequence[int] | None = None,
    condition: str | None = None,
    on: str = "real",
    n_positions: int = 5,
    seed: int = 0,
) -> dict[float, float]:
    """Sweep repair strength ``alpha`` on the finetuned model, returning ``{alpha: mean_nll}``.

    At each ``alpha`` the direction is subtracted at the response positions; the
    peak-and-collapse shape (vs. random / wrong-domain controls) is the paper's
    causal-restoration signature.
    """
    samples = D.to_samples(samples)
    prepared = D.prepare(D.degrade(samples, on, seed=seed), pair.processor, n_positions=n_positions)
    layer_list = list(layers) if layers is not None else trace.layers
    base_dirs = {int(L): trace.direction(L, condition=condition, position="mean") for L in layer_list}

    curve: dict[float, float] = {}
    for alpha in alphas:
        additives = {L: (-float(alpha)) * vec for L, vec in base_dirs.items()}
        vals = []
        for ex in prepared:
            with steer(pair.finetuned, additives, positions=list(ex.assistant_positions)):
                vals.append(_assistant_nll(pair.finetuned, ex))
        curve[float(alpha)] = sum(vals) / len(vals)
    return curve
