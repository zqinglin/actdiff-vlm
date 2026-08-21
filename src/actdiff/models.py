"""Load a base + finetuned VLM pair without touching Hydra configs.

``load_pair`` accepts Hugging Face ids, local checkpoint paths, LoRA adapters, or
already-loaded ``nn.Module`` objects, and returns a :class:`VLMPair` that the rest
of the toolkit operates on.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import torch

from . import _engine as E


def _model_cfg(
    model_id: str,
    *,
    base_model_id: str | None = None,
    is_lora: bool = False,
    vlm_family: str | None = None,
    dtype: str = "bfloat16",
    device_map: str | None = "auto",
    attn_implementation: str | None = None,
    trust_remote_code: bool = True,
    subfolder: str = "",
) -> SimpleNamespace:
    """Build the minimal duck-typed config that the engine loader reads via getattr."""
    return SimpleNamespace(
        model_id=model_id,
        base_model_id=base_model_id,
        is_lora=is_lora,
        vlm_family=vlm_family,
        dtype=dtype,
        device_map=device_map,
        attn_implementation=attn_implementation,
        trust_remote_code=trust_remote_code,
        subfolder=subfolder,
    )


@dataclass
class VLMPair:
    """A base VLM and its narrowly finetuned counterpart, sharing one processor."""

    base: torch.nn.Module
    finetuned: torch.nn.Module
    processor: Any
    family: str
    base_id: str | None = None
    finetuned_id: str | None = None
    num_layers: int = field(default=0)
    hidden_size: int = field(default=0)

    def __post_init__(self) -> None:
        if not self.num_layers:
            self.num_layers = E.get_num_layers(self.finetuned)
        if not self.hidden_size:
            self.hidden_size = E.get_hidden_size(self.finetuned)

    @property
    def device(self) -> torch.device:
        return E.model_device(self.finetuned)

    def all_layers(self) -> list[int]:
        return list(range(self.num_layers))


def load_pair(
    base: str | torch.nn.Module,
    finetuned: str | torch.nn.Module,
    *,
    lora: bool = False,
    processor: Any | None = None,
    vlm_family: str | None = None,
    dtype: str = "bfloat16",
    device_map: str | None = "auto",
) -> VLMPair:
    """Load a (base, finetuned) VLM pair.

    Parameters
    ----------
    base, finetuned:
        Hugging Face ids, local paths, or already-loaded ``nn.Module`` objects.
    lora:
        If ``True``, ``finetuned`` is treated as a LoRA adapter applied on top of
        ``base`` (so ``base`` must be an id/path, not a preloaded module).
    processor:
        Optional preloaded processor; otherwise it is loaded from ``base``.
    vlm_family:
        Override family inference (qwen2_vl / qwen25_vl / llava_next / mllama).
    """
    base_id = base if isinstance(base, str) else None
    ft_id = finetuned if isinstance(finetuned, str) else None

    if isinstance(base, torch.nn.Module):
        base_model = base.eval()
    else:
        base_model = E.load_hf_vlm_model(
            _model_cfg(base, vlm_family=vlm_family, dtype=dtype, device_map=device_map)
        )

    if isinstance(finetuned, torch.nn.Module):
        ft_model = finetuned.eval()
    elif lora:
        if base_id is None:
            raise ValueError("lora=True requires `base` to be an id/path, not a module")
        ft_model = E.load_hf_vlm_model(
            _model_cfg(
                finetuned,
                base_model_id=base_id,
                is_lora=True,
                vlm_family=vlm_family,
                dtype=dtype,
                device_map=device_map,
            )
        )
    else:
        ft_model = E.load_hf_vlm_model(
            _model_cfg(
                finetuned,
                base_model_id=base_id,
                vlm_family=vlm_family,
                dtype=dtype,
                device_map=device_map,
            )
        )

    if processor is None:
        proc_ref = base_id or ft_id
        if proc_ref is None:
            raise ValueError(
                "Pass `processor=` when both models are preloaded modules."
            )
        processor = E.load_processor(proc_ref, model_cfg=_model_cfg(proc_ref, vlm_family=vlm_family))

    family = E.infer_vlm_family(base_id or ft_id, vlm_family)
    return VLMPair(
        base=base_model,
        finetuned=ft_model,
        processor=processor,
        family=family,
        base_id=base_id,
        finetuned_id=ft_id,
    )
