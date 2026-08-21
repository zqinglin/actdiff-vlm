"""Training-time prevention: the first-moment (mu-shift) regulariser.

The paper's headline mitigation is a single regulariser added to ordinary
finetuning that pulls the finetuned assistant-token activations back toward the
base model's, at one anchor layer:

    L = L_CE  +  lambda_mu * || mean_x h_ft(x; l*, p*) - mean_x h_base(x; l*, p*) ||^2

:class:`MuShiftTrainer` is a drop-in ``transformers.Trainer`` subclass that adds
this term on top of your own dataset / collator / (PEFT) model. It shrinks the
diagnostic trace by 20-64x across the paper's three domains while improving
generic NLL.

The full method-aligned trainer used in the paper (B1 + the counterfactual-KL
variant B2 and its cross-domain pools) lives in the reproduction package under
``reproduction/scripts/experiments/train_lora_method_aligned.py``.
"""
from __future__ import annotations

from typing import Any, Callable

import torch
from transformers import Trainer

from .repair import _decoder_layers


class AnchorHook:
    """Forward hook capturing the first ``n_positions`` response-token hidden states."""

    def __init__(self, n_positions: int, response_index_provider: Callable[[], torch.Tensor | None] | None = None):
        self.n_positions = int(n_positions)
        self.response_index_provider = response_index_provider
        self.captured: torch.Tensor | None = None  # (B, n_positions, D)

    def __call__(self, module: Any, inputs: Any, output: Any) -> Any:
        hs = output[0] if isinstance(output, (tuple, list)) else output
        seq_len = hs.size(1)
        idx = self.response_index_provider() if self.response_index_provider is not None else None
        if idx is None or idx.size(0) != hs.size(0) or int(idx.max().item()) >= seq_len:
            n = min(self.n_positions, seq_len)
            self.captured = hs[:, :n, :]
        else:
            gather_idx = idx.to(hs.device).unsqueeze(-1).expand(-1, -1, hs.size(-1))
            self.captured = torch.gather(hs, 1, gather_idx)
        return output


def response_positions_from_labels(labels: torch.Tensor, n_positions: int) -> torch.Tensor:
    """(B, n_positions) indices of the first ``n_positions`` supervised (label != -100) tokens."""
    B, T = labels.shape
    mask = labels.ne(-100)
    out = torch.zeros(B, n_positions, dtype=torch.long, device=labels.device)
    for b in range(B):
        row_idx = mask[b].nonzero(as_tuple=False).squeeze(-1)
        if row_idx.numel() == 0:
            continue
        take = row_idx[:n_positions]
        out[b, : take.numel()] = take
        if take.numel() < n_positions:  # pad short rows with the last valid index
            out[b, take.numel() :] = take[-1]
    return out


def mu_shift_loss(h_ft: torch.Tensor, h_base: torch.Tensor) -> torch.Tensor:
    """|| mean_batch(h_ft) - mean_batch(h_base) ||^2, averaged over (position, dim)."""
    mean_ft = h_ft.float().mean(dim=0)
    mean_base = h_base.float().mean(dim=0)
    return ((mean_ft - mean_base) ** 2).mean()


class MuShiftTrainer(Trainer):
    """``transformers.Trainer`` with the first-moment (B1) regulariser.

    Extra keyword arguments beyond the standard ``Trainer``:

    base_model : the frozen base VLM (same architecture as the model being finetuned).
    anchor_layer : decoder-block index at which to match activations.
    anchor_n_positions : number of leading response tokens to match.
    lambda_mu : regulariser weight.
    """

    def __init__(
        self,
        *args: Any,
        base_model: torch.nn.Module,
        anchor_layer: int,
        anchor_n_positions: int = 8,
        lambda_mu: float = 1.0,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.lambda_mu = float(lambda_mu)
        self.anchor_layer = int(anchor_layer)
        self.anchor_n_positions = int(anchor_n_positions)

        self._base_model = base_model.eval()
        for p in self._base_model.parameters():
            p.requires_grad_(False)

        self._resp_idx: torch.Tensor | None = None
        self._ft_hook = AnchorHook(anchor_n_positions, response_index_provider=lambda: self._resp_idx)
        self._base_hook = AnchorHook(anchor_n_positions, response_index_provider=lambda: self._resp_idx)
        _decoder_layers(self.model)[self.anchor_layer].register_forward_hook(self._ft_hook)
        _decoder_layers(self._base_model)[self.anchor_layer].register_forward_hook(self._base_hook)

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs["labels"]
        ft_dev = next(model.parameters()).device
        self._resp_idx = response_positions_from_labels(labels, self.anchor_n_positions).to(ft_dev)

        outputs = model(**inputs)
        loss_ce = outputs.loss

        base_dev = next(self._base_model.parameters()).device
        with torch.no_grad():
            base_inputs = {
                k: (v.to(base_dev) if torch.is_tensor(v) else v)
                for k, v in inputs.items()
                if k != "labels"
            }
            self._base_model(**base_inputs)

        loss = loss_ce
        h_ft, h_base = self._ft_hook.captured, self._base_hook.captured
        if self.lambda_mu > 0 and h_ft is not None and h_base is not None:
            loss = loss_ce + self.lambda_mu * mu_shift_loss(h_ft, h_base.to(ft_dev)).to(loss_ce.dtype)

        return (loss, outputs) if return_outputs else loss
