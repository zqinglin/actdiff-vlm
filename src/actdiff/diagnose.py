"""Diagnostic probe: extract the persistent domain-prior trace.

The trace is the first-moment (mean) difference between finetuned and base
assistant-token hidden states, per (layer, position), measured under several
image-degradation conditions. A trace that survives ``blank`` and ``gaussian``
inputs is image-agnostic — the signature of a persistent domain prior.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn.functional as F

from . import _engine as E
from . import data as D

DEFAULT_CONDITIONS = ("real", "shuffled", "text_only", "blank", "gaussian")


@dataclass
class Trace:
    """First-moment ft-vs-base direction per (condition, layer) with shape [n_pos, D]."""

    directions: dict[str, dict[int, torch.Tensor]]
    layers: list[int]
    n_positions: int
    conditions: list[str]
    primary: str = "real"
    meta: dict[str, Any] = field(default_factory=dict)

    # -- access -------------------------------------------------------------
    def direction(self, layer: int, condition: str | None = None, position: str | int = "mean") -> torch.Tensor:
        """The raw mean-diff vector at a layer (aggregated over positions)."""
        cond = condition or self.primary
        vec = self.directions[cond][int(layer)]  # [n_pos, D]
        if position == "mean":
            return vec.mean(0)
        if position == "concat":
            return vec.reshape(-1)
        return vec[int(position)]

    def as_layer_vectors(self, condition: str | None = None, position: str | int = "mean") -> dict[int, torch.Tensor]:
        """{layer: vector} for inference-time repair."""
        return {L: self.direction(L, condition=condition, position=position) for L in self.layers}

    # -- persistence --------------------------------------------------------
    def persistence(self, ref: str = "real", against: Sequence[str] = ("blank", "gaussian")) -> dict[int, float]:
        """Per-layer cosine between the reference-condition trace and degraded-input traces.

        ~1.0 means the trace is unchanged when the image is destroyed → image-agnostic.
        """
        against = [c for c in against if c in self.directions]
        out: dict[int, float] = {}
        for L in self.layers:
            ref_vec = self.directions[ref][L].reshape(-1)
            sims = [
                float(F.cosine_similarity(ref_vec, self.directions[c][L].reshape(-1), dim=0))
                for c in against
            ]
            out[L] = float(sum(sims) / len(sims)) if sims else float("nan")
        return out

    def norms(self, condition: str | None = None) -> dict[int, float]:
        cond = condition or self.primary
        return {L: float(self.directions[cond][L].mean(0).norm()) for L in self.layers}

    def summary(self) -> dict[str, Any]:
        """Compact description: strongest layer, mean persistence, peak layer."""
        norms = self.norms()
        persist = self.persistence()
        peak_layer = max(norms, key=norms.get) if norms else None
        mean_persist = float(sum(persist.values()) / len(persist)) if persist else float("nan")
        return {
            "peak_layer": peak_layer,
            "peak_norm": norms.get(peak_layer) if peak_layer is not None else None,
            "mean_persistence": mean_persist,
            "n_layers": len(self.layers),
            "n_positions": self.n_positions,
            "conditions": self.conditions,
            **self.meta,
        }

    # -- io -----------------------------------------------------------------
    def save(self, path: str | Path) -> None:
        torch.save(
            {
                "directions": {c: {L: v.cpu() for L, v in d.items()} for c, d in self.directions.items()},
                "layers": self.layers,
                "n_positions": self.n_positions,
                "conditions": self.conditions,
                "primary": self.primary,
                "meta": self.meta,
            },
            str(path),
        )

    @classmethod
    def load(cls, path: str | Path) -> "Trace":
        blob = torch.load(str(path), map_location="cpu")
        return cls(
            directions=blob["directions"],
            layers=list(blob["layers"]),
            n_positions=int(blob["n_positions"]),
            conditions=list(blob["conditions"]),
            primary=blob.get("primary", "real"),
            meta=blob.get("meta", {}),
        )


def extract_trace(
    pair,
    samples: list,
    *,
    conditions: Sequence[str] = DEFAULT_CONDITIONS,
    layers: Sequence[int] | None = None,
    n_positions: int = 5,
    seed: int = 0,
    dtype: torch.dtype = torch.float32,
) -> Trace:
    """Extract the persistent domain-prior trace for a :class:`VLMPair`.

    For every condition, degrade the images, capture the first ``n_positions``
    assistant-token hidden states from both models at ``layers``, and store the
    mean finetuned-minus-base difference per (layer, position).
    """
    layers = list(layers) if layers is not None else pair.all_layers()
    samples = D.to_samples(samples)

    directions: dict[str, dict[int, torch.Tensor]] = {}
    for cond in conditions:
        prepared = D.prepare(D.degrade(samples, cond, seed=seed), pair.processor, n_positions=n_positions)
        base_acts = E.extract_language_position_activations(pair.base, prepared, layers, dtype=dtype, model_label="base")
        ft_acts = E.extract_language_position_activations(pair.finetuned, prepared, layers, dtype=dtype, model_label="finetuned")
        directions[cond] = {
            int(L): (ft_acts[int(L)].mean(0) - base_acts[int(L)].mean(0)) for L in layers
        }

    primary = "real" if "real" in directions else list(directions)[0]
    return Trace(
        directions=directions,
        layers=[int(L) for L in layers],
        n_positions=n_positions,
        conditions=list(conditions),
        primary=primary,
        meta={
            "base": pair.base_id,
            "finetuned": pair.finetuned_id,
            "family": pair.family,
            "n_samples": len(samples),
        },
    )
