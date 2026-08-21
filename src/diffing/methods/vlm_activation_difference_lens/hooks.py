from __future__ import annotations

from typing import Any, Dict, List

import torch

from .data import PreparedVLMExample


def _model_device(model: torch.nn.Module) -> torch.device:
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _model_dtype(model: torch.nn.Module) -> torch.dtype:
    try:
        return next(model.parameters()).dtype
    except StopIteration:
        return torch.float32


def _move_model_input(value: Any, *, device: torch.device, dtype: torch.dtype) -> Any:
    if isinstance(value, torch.Tensor):
        if value.is_floating_point():
            return value.to(device=device, dtype=dtype, non_blocking=True)
        return value.to(device=device, non_blocking=True)
    if isinstance(value, list):
        return [_move_model_input(item, device=device, dtype=dtype) for item in value]
    if isinstance(value, tuple):
        return tuple(_move_model_input(item, device=device, dtype=dtype) for item in value)
    if isinstance(value, dict):
        return {
            key: _move_model_input(item, device=device, dtype=dtype)
            for key, item in value.items()
        }
    return value


def _get_hidden_size(model: Any) -> int:
    if hasattr(model, "config") and hasattr(model.config, "hidden_size"):
        return int(model.config.hidden_size)
    if hasattr(model, "config") and hasattr(model.config, "text_config"):
        return int(model.config.text_config.hidden_size)
    if hasattr(model, "language_model"):
        return _get_hidden_size(model.language_model)
    raise ValueError("Could not determine model hidden size")


def _get_num_layers(model: Any) -> int:
    if hasattr(model, "config") and hasattr(model.config, "num_hidden_layers"):
        return int(model.config.num_hidden_layers)
    if hasattr(model, "config") and hasattr(model.config, "text_config"):
        return int(model.config.text_config.num_hidden_layers)
    if hasattr(model, "language_model"):
        return _get_num_layers(model.language_model)
    raise ValueError("Could not determine number of language layers")


@torch.no_grad()
def extract_language_position_activations(
    model: Any,
    prepared_examples: List[PreparedVLMExample],
    layers: List[int],
    *,
    dtype: torch.dtype = torch.float32,
    model_label: str | None = None,
) -> Dict[int, torch.Tensor]:
    """Extract language hidden states at assistant response positions.

    Returns dict[layer] -> Tensor[num_examples, n_positions, hidden_dim]. Layer
    indices are decoder block indices, so hidden_states[layer + 1] is used.
    """
    assert len(prepared_examples) > 0
    assert len(layers) > 0
    n_positions = len(prepared_examples[0].assistant_positions)
    assert n_positions > 0
    hidden_size = _get_hidden_size(model)
    num_layers = _get_num_layers(model)
    for layer in layers:
        assert 0 <= int(layer) < num_layers, f"Layer {layer} outside [0,{num_layers})"

    model.eval()
    device = _model_device(model)
    model_dtype = _model_dtype(model)
    out: Dict[int, list[torch.Tensor]] = {int(layer): [] for layer in layers}
    for example_idx, example in enumerate(prepared_examples):
        assert len(example.assistant_positions) == n_positions
        model_inputs: dict[str, Any] = {}
        for key, value in example.inputs.items():
            model_inputs[key] = _move_model_input(value, device=device, dtype=model_dtype)
        outputs = model(
            **model_inputs,
            output_hidden_states=True,
            use_cache=False,
            return_dict=True,
        )
        hidden_states = outputs.hidden_states
        assert hidden_states is not None
        for layer in layers:
            hs = hidden_states[int(layer) + 1][0]  # [seq, hidden]
            seq_len = int(hs.shape[0])
            invalid_positions = [
                int(pos) for pos in example.assistant_positions if int(pos) < 0 or int(pos) >= seq_len
            ]
            if invalid_positions:
                model_name = model_label or model.__class__.__name__
                raise ValueError(
                    "Assistant token positions fall outside the hidden-state sequence "
                    f"for {model_name}: invalid_positions={invalid_positions[:8]}, "
                    f"seq_len={seq_len}, input_len={int(example.input_ids.numel())}, "
                    f"prefix_len={int(example.prefix_len)}, example_index={example_idx}, layer={int(layer)}"
                )
            positions = torch.tensor(example.assistant_positions, dtype=torch.long, device=hs.device)
            selected = hs.index_select(0, positions).detach().to("cpu", dtype=dtype)
            assert selected.shape == (n_positions, hidden_size)
            out[int(layer)].append(selected)
        del hidden_states
        del outputs
        del model_inputs
        if torch.cuda.is_available() and (example_idx + 1) % 8 == 0:
            torch.cuda.empty_cache()

    return {layer: torch.stack(tensors, dim=0) for layer, tensors in out.items()}


@torch.no_grad()
def project_with_lm_head(
    model: Any, latent: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Project a latent vector through a HF causal LM norm/head pair."""
    hidden_size = _get_hidden_size(model)
    if latent.shape[-1] != hidden_size:
        raise ValueError(
            f"Latent hidden dim {latent.shape[-1]} does not match model hidden size {hidden_size}"
        )
    device = _model_device(model)
    dtype = next(model.parameters()).dtype
    latent_dev = latent.to(device=device, dtype=dtype)

    text_model = getattr(model, "model", None)
    norm = getattr(text_model, "norm", None) if text_model is not None else None
    if norm is None:
        language_model = getattr(model, "language_model", None)
        text_model = getattr(language_model, "model", None) if language_model is not None else None
        norm = getattr(text_model, "norm", None) if text_model is not None else None
    if norm is None:
        norm = getattr(model, "norm", None)
    if norm is None:
        language_model = getattr(model, "language_model", None)
        norm = getattr(language_model, "norm", None) if language_model is not None else None
    if norm is None:
        normed = latent_dev
    else:
        normed = norm(latent_dev)

    lm_head = getattr(model, "lm_head", None)
    if lm_head is None:
        language_model = getattr(model, "language_model", None)
        lm_head = getattr(language_model, "lm_head", None) if language_model is not None else None
    if lm_head is None:
        raise ValueError("Model does not expose lm_head for logit lens projection")
    logits = lm_head(normed)
    inv_logits = lm_head(-normed)
    return logits.softmax(dim=-1).cpu(), inv_logits.softmax(dim=-1).cpu()
