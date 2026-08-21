"""Thin shims over the diffing-toolkit VLM-ADL engine.

The public `actdiff` API is a facade: it reuses the tested primitives inside
``diffing.methods.vlm_activation_difference_lens`` and returns plain Python /
torch objects instead of writing Hydra-driven result trees. Importing the
engine's private helpers here (and nowhere else) keeps that coupling in one file.
"""
from __future__ import annotations

from diffing.methods.vlm_activation_difference_lens.method import (
    _load_hf_vlm_model as load_hf_vlm_model,
    _load_processor as load_processor,
    _generate_vlm_messages as generate_vlm_messages,
)
from diffing.methods.vlm_activation_difference_lens.hooks import (
    extract_language_position_activations,
    project_with_lm_head,
    _get_num_layers as get_num_layers,
    _get_hidden_size as get_hidden_size,
    _model_device as model_device,
)
from diffing.methods.vlm_activation_difference_lens.data import (
    VLMSample,
    PreparedVLMExample,
    infer_vlm_family,
    normalize_sample,
    apply_vlm_probe_condition,
    prepare_vlm_example,
)

# Friendly condition name -> engine condition string.
CONDITION_ALIASES = {
    "real": "correct",
    "correct": "correct",
    "shuffled": "shuffled_image",
    "text_only": "text_only",
    "blank": "blank_image",
    "gaussian": "gaussian_noise",
}

__all__ = [
    "load_hf_vlm_model",
    "load_processor",
    "generate_vlm_messages",
    "extract_language_position_activations",
    "project_with_lm_head",
    "get_num_layers",
    "get_hidden_size",
    "model_device",
    "VLMSample",
    "PreparedVLMExample",
    "infer_vlm_family",
    "normalize_sample",
    "apply_vlm_probe_condition",
    "prepare_vlm_example",
    "CONDITION_ALIASES",
]
