"""Method-aligned LoRA trainer for Exp 13B (+ Exp 13D marginalised KL).

Drops in beside ``scripts/train_vlm_qwen_lora.py`` and reuses its dataset /
collator / LoRA config. Adds two optional regularizers:

* B1 -- mu-shift regularizer
    L_mu = || mean_x[ h_ft(x; l*, p*) ] - mean_x[ h_base(x; l*, p*) ] ||^2
  attacking the "persistent domain prior" (Prop. 1 / 06-appendix.tex).

* B2 -- counterfactual KL anchor
    L_KL = KL( P_base(.| text, corrupt-image) || P_ft(.| text, corrupt-image) )
  attacking the image-grounding collapse documented in Exp 11. The
  ``--kl-corruption-mix`` flag picks which corruption(s):
    * "blank"  (default)            -- original B2 (per-channel batch mean).
    * "multi"                       -- Exp 13D-multi: average KL over 4
       corruption types (blank, gaussian, same-domain CF, cross-domain CF).
    * "sameCF"                      -- Exp 13D-cf: use ONE same-domain CF
       sample instead of blank.

Total loss:
    L = L_CE(domain-data) + lambda_mu * L_mu + lambda_kl * L_KL.

Design notes
------------
* h_ft and h_base are read from the *output* of
  ``model.model.language_model.layers[anchor_layer]``. We use the underlying
  base ``Qwen2_5_VLForConditionalGeneration`` for both forwards; the LoRA-wrapped
  model's underlying layers are the same objects so a single forward hook on the
  ft side and a parallel hook on the base side give us aligned activations.
* For multimodal Qwen2.5-VL the canonical message format puts the image *first*
  inside the user turn. The early-layer "anchor position" indices (0..7) used in
  Exp 3 correspond to the first 8 tokens of the **assistant response** -- i.e.
  the tokens whose labels are non-(-100). We grab them with the
  ``assistant_first_n_positions`` mask computed from labels.
* For B2 we replace ``pixel_values`` with the per-channel global mean over the
  batch (a gray plate), keeping the same input_ids / attention_mask / image
  grid sizes. We then compute KL on the **response-token positions only** to
  stay aligned with the CE supervision.

CLI flags add ``--method`` (pure_domain / mu_shift / cf_kl / mu_shift_cf_kl),
``--lambda-mu``, ``--lambda-kl``, ``--anchor-layer``, ``--anchor-position``,
and ``--max-train-steps`` (lets the smoke test run e.g. 100 steps).
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from loguru import logger
from torch.utils.data import Dataset
from transformers import (
    AutoProcessor,
    Qwen2_5_VLForConditionalGeneration,
    Trainer,
    TrainingArguments,
)

ROOT_DIR = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT_DIR / "scripts"
SRC_DIR = ROOT_DIR / "src"
for path in (SCRIPTS_DIR, SRC_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

# Reuse dataset/collator/model-builder from the canonical trainer.
from train_vlm_qwen_lora import (  # noqa: E402
    LocalCanonicalVLMDataset,
    VLMTrainCollator,
    _build_model,
    _portable_model_ref,
    _resolve_model_ref,
    _to_portable_path_str,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _ensure_safe_output_dir(output_dir: Path, *, resume_from_checkpoint: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    if resume_from_checkpoint.strip():
        return
    allowed = {"job_summary_resolved.json"}
    remaining = [p.name for p in output_dir.iterdir() if p.name not in allowed]
    if remaining:
        raise ValueError(
            f"Output dir {output_dir} is not empty: {remaining}. "
            "Use a fresh directory or pass --resume-from-checkpoint."
        )


def _peft_base_qwen(model: Any) -> Any:
    """Return the inner ``Qwen2_5_VLForConditionalGeneration``.

    Works whether ``model`` is a PEFT wrapper or the raw HF model.
    """
    base = model
    for _ in range(4):
        next_layer = getattr(base, "base_model", None)
        if next_layer is None:
            break
        base = next_layer
        # PEFT's PeftModel wraps the model under .base_model.model
        inner = getattr(base, "model", None)
        if inner is not None and inner.__class__.__name__.startswith("Qwen2"):
            return inner
    inner = getattr(base, "model", None)
    if inner is not None and inner.__class__.__name__.startswith("Qwen2"):
        return inner
    return base


def _language_layers(qwen_model: Any) -> Any:
    """Return the ``ModuleList`` of decoder layers for Qwen2.5-VL."""
    candidates = [
        ("model", "language_model", "layers"),
        ("language_model", "layers"),
        ("model", "layers"),
    ]
    for attrs in candidates:
        obj = qwen_model
        ok = True
        for a in attrs:
            if not hasattr(obj, a):
                ok = False
                break
            obj = getattr(obj, a)
        if ok:
            return obj
    raise AttributeError(
        f"Cannot locate decoder layers on {type(qwen_model).__name__}; "
        "checked attrs: " + ", ".join(".".join(c) for c in candidates)
    )


@dataclass
class AnchorHook:
    """Forward hook that captures the first ``n_positions`` response-token
    hidden states from a single decoder layer.

    The decoder layer output is a tuple ``(hidden_states, ...)``. We index
    ``hidden_states[:, response_positions[:, :n_positions], :]``.
    """

    n_positions: int = 1
    captured: torch.Tensor | None = None  # (B, n_positions, D)
    response_index_provider: Any = None  # callable returning (B, n_positions) long tensor

    def __call__(self, module: Any, inputs: Any, output: Any) -> Any:
        hs = output[0] if isinstance(output, (tuple, list)) else output
        T = hs.size(1)
        if self.response_index_provider is None:
            n = min(self.n_positions, T)
            self.captured = hs[:, :n, :]
        else:
            idx = self.response_index_provider()  # (B, n_pos) long
            if idx is None or idx.size(0) != hs.size(0) or int(idx.max().item()) >= T:
                # Fall back: indices don't fit this forward's batch/length.
                # We do NOT call torch.gather (would crash on OOB indices) --
                # use a plain slice so the autograd path is well-defined.
                n = min(self.n_positions, T)
                self.captured = hs[:, :n, :]
            else:
                gather_idx = idx.to(hs.device).unsqueeze(-1).expand(-1, -1, hs.size(-1))
                self.captured = torch.gather(hs, 1, gather_idx)
        return output


# ---------------------------------------------------------------------------
# Custom Trainer
# ---------------------------------------------------------------------------


class MethodAlignedTrainer(Trainer):
    """Trainer that injects B1 (mu-shift) and B2 (counterfactual KL) losses."""

    def __init__(
        self,
        *args: Any,
        base_model: Any,
        method: str,
        lambda_mu: float,
        lambda_kl: float,
        anchor_layer: int,
        anchor_n_positions: int,
        processor: Any,
        log_every: int = 10,
        kl_corruption_mix: str = "blank",
        cf_pool_size: int = 64,
        cf_train_manifest: str | None = None,
        cf_cross_domain_key: str = "adaptllm_food",
        cf_seed: int = 42,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self._mode = method
        self._lambda_mu = float(lambda_mu)
        self._lambda_kl = float(lambda_kl)
        self._anchor_layer = int(anchor_layer)
        self._anchor_n_positions = int(anchor_n_positions)
        self._processor = processor
        self._log_every = max(1, int(log_every))
        self._step_counter = 0
        self._kl_corruption_mix = str(kl_corruption_mix)
        self._cf_pool_size = int(cf_pool_size)
        self._cf_train_manifest = cf_train_manifest
        self._cf_cross_domain_key = cf_cross_domain_key
        self._cf_seed = int(cf_seed)

        # Base model (frozen)
        self._base_model = base_model
        self._base_model.eval()
        for p in self._base_model.parameters():
            p.requires_grad_(False)

        # Mu-shift hooks (registered on demand inside compute_loss)
        self._need_mu = method in {"mu_shift", "mu_shift_cf_kl"}
        self._need_kl = method in {"cf_kl", "mu_shift_cf_kl"}

        # Decide which corruption types the KL loss should average over.
        if self._need_kl:
            if self._kl_corruption_mix == "blank":
                self._corruption_types: tuple[str, ...] = ("blank",)
            elif self._kl_corruption_mix == "multi":
                self._corruption_types = (
                    "blank", "gaussian", "same_cf", "cross_cf",
                )
            elif self._kl_corruption_mix == "sameCF":
                self._corruption_types = ("same_cf",)
            else:
                raise ValueError(
                    f"Unknown kl_corruption_mix: {self._kl_corruption_mix}"
                )
        else:
            self._corruption_types = ()

        # Pool of pre-tokenized CF batches for the non-blank corruption types.
        # Each entry is a fully prepared model_inputs dict (on CPU).
        self._cf_pools: dict[str, list[dict[str, torch.Tensor]]] = {}
        self._cf_pool_cursor: dict[str, int] = {}
        if self._need_kl and any(c in self._corruption_types for c in ("same_cf", "cross_cf")):
            self._build_cf_pools()

        # Per-step response-position index holder.
        self._response_idx_ft: torch.Tensor | None = None
        self._response_idx_base: torch.Tensor | None = None
        self._ft_hook = AnchorHook(
            n_positions=anchor_n_positions,
            response_index_provider=lambda: self._response_idx_ft,
        )
        self._base_hook = AnchorHook(
            n_positions=anchor_n_positions,
            response_index_provider=lambda: self._response_idx_base,
        )

        ft_qwen = _peft_base_qwen(self.model)
        base_qwen = _peft_base_qwen(self._base_model)
        ft_layers = _language_layers(ft_qwen)
        base_layers = _language_layers(base_qwen)
        self._ft_layer_module = ft_layers[self._anchor_layer]
        self._base_layer_module = base_layers[self._anchor_layer]
        # Always-on hooks (cheap; hidden_states slicing is the only work).
        self._ft_layer_module.register_forward_hook(self._ft_hook)
        self._base_layer_module.register_forward_hook(self._base_hook)

        # Snapshot original padding side to be polite.
        self._orig_pad = getattr(self._processor.tokenizer, "padding_side", "right")

        logger.info(
            f"[Exp13B] MethodAlignedTrainer ready: method={method} "
            f"lambda_mu={lambda_mu} lambda_kl={lambda_kl} "
            f"anchor_layer={anchor_layer} anchor_n_pos={anchor_n_positions} "
            f"need_mu={self._need_mu} need_kl={self._need_kl}"
        )

    # ------------------------------------------------------------------
    # Response-position bookkeeping
    # ------------------------------------------------------------------

    @staticmethod
    def _response_positions_from_labels(
        labels: torch.Tensor, n_positions: int
    ) -> torch.Tensor:
        """Return (B, n_positions) long indices of the first ``n_positions``
        assistant-response tokens per row. Falls back to the first non-padding
        position if a row has fewer response tokens than requested.
        """
        B, T = labels.shape
        mask = labels.ne(-100)
        out = torch.zeros(B, n_positions, dtype=torch.long, device=labels.device)
        for b in range(B):
            row_idx = mask[b].nonzero(as_tuple=False).squeeze(-1)
            if row_idx.numel() == 0:
                out[b] = torch.arange(n_positions, device=labels.device).clamp_max(T - 1)
                continue
            take = row_idx[:n_positions]
            if take.numel() < n_positions:
                pad = take[-1].repeat(n_positions - take.numel())
                take = torch.cat([take, pad], dim=0)
            out[b] = take
        return out

    @staticmethod
    def _response_mask_from_labels(labels: torch.Tensor) -> torch.Tensor:
        return labels.ne(-100)

    # ------------------------------------------------------------------
    # Loss computation
    # ------------------------------------------------------------------

    # === [SEQ_BACKWARD] sequential-backward training_step ===
    # Overrides HF Trainer.training_step to call backward twice (once after
    # CE+L_mu, once after KL). This halves peak activation memory by releasing
    # CE forward's checkpoint tensors before the KL forward allocates new ones.
    # Without this, food (median 928 chars assistant text) OOMs at ~57 GB on
    # single 64 GB GPU; with this, peak drops to ~30 GB.
    def training_step(self, model, inputs, num_items_in_batch=None):
        model.train()
        inputs = self._prepare_inputs(inputs)
        grad_accum = max(1, int(self.args.gradient_accumulation_steps))

        # --- Phase A: CE + L_mu (one ft forward + one base forward) ---
        loss_ce, loss_mu = self._compute_ce_mu(model, inputs)
        loss_phase_a = loss_ce + self._lambda_mu * loss_mu
        self.accelerator.backward(loss_phase_a / grad_accum)
        # CE forward activations released here.

        # --- Phase B: KL (one ft forward + one base forward on corrupted) ---
        loss_kl = torch.zeros((), device=loss_ce.device, dtype=loss_ce.dtype)
        if self._need_kl and self._lambda_kl > 0:
            loss_kl = self._compute_kl_only(model, inputs)
            self.accelerator.backward((self._lambda_kl * loss_kl) / grad_accum)

        # Combined loss for logging only (no backward).
        total = (loss_ce.detach() + self._lambda_mu * loss_mu.detach()
                 + self._lambda_kl * loss_kl.detach())

        self._step_counter += 1
        if self._step_counter % self._log_every == 0:
            logger.info(
                f"[Exp13B] step={self._step_counter} "
                f"L_CE={float(loss_ce.detach().item()):.4f} "
                f"L_mu={float(loss_mu.detach().item()):.6f} "
                f"L_KL={float(loss_kl.detach().item()):.6f} "
                f"total={float(total.item()):.4f}"
            )

        return total / grad_accum

    def _compute_ce_mu(self, model, inputs):
        """Phase A: CE forward + base forward (for L_mu).

        Returns (loss_ce, loss_mu). Does NOT compute backward.
        """
        labels = inputs["labels"]
        ft_dev = next(model.parameters()).device
        if self._need_mu:
            self._response_idx_ft = self._response_positions_from_labels(
                labels, self._anchor_n_positions
            ).to(ft_dev)
            self._response_idx_base = self._response_idx_ft
        else:
            self._response_idx_ft = None
            self._response_idx_base = None

        outputs = model(**inputs)
        loss_ce = outputs.loss
        loss_mu = torch.zeros((), device=loss_ce.device, dtype=loss_ce.dtype)

        if self._need_mu:
            base_dev = next(self._base_model.parameters()).device
            with torch.no_grad():
                base_inputs = {
                    k: (v.to(base_dev) if torch.is_tensor(v) else v)
                    for k, v in inputs.items() if k != "labels"
                }
                _ = self._base_model(**base_inputs)
            h_ft = self._ft_hook.captured
            h_base = self._base_hook.captured
            if h_ft is not None and h_base is not None:
                if h_base.device != ft_dev:
                    h_base = h_base.to(ft_dev)
                mean_ft = h_ft.float().mean(dim=0)
                mean_base = h_base.float().mean(dim=0)
                loss_mu = ((mean_ft - mean_base) ** 2).mean().to(loss_ce.dtype)
        return loss_ce, loss_mu

    def _compute_kl_only(self, model, inputs):
        """Phase B: KL forward (ft on corrupted + base on corrupted).

        Returns loss_kl (a scalar tensor on ft device). Does NOT backward.
        """
        ft_dev = next(model.parameters()).device
        base_dev = next(self._base_model.parameters()).device
        _saved_resp_idx_ft = self._response_idx_ft
        _saved_resp_idx_base = self._response_idx_base
        self._response_idx_ft = None
        self._response_idx_base = None
        kls = []
        if self._kl_corruption_mix == "multi" and len(self._corruption_types) > 1:
            corr_iter = (
                self._corruption_types[
                    self._step_counter % len(self._corruption_types)
                ],
            )
        else:
            corr_iter = self._corruption_types
        for corr in corr_iter:
            corr_inputs = self._build_corruption_inputs(inputs, corr, ft_dev)
            if corr_inputs is None:
                continue
            base_corr_inputs = {
                k: (v.to(base_dev) if torch.is_tensor(v) else v)
                for k, v in corr_inputs.items() if k != "labels"
            }
            with torch.no_grad():
                base_out = self._base_model(**base_corr_inputs)
            ft_out = model(**{k: v for k, v in corr_inputs.items() if k != "labels"})
            base_logits = base_out.logits
            ft_logits = ft_out.logits
            if base_logits.device != ft_dev:
                base_logits = base_logits.to(ft_dev)
            resp_mask = self._response_mask_from_labels(corr_inputs["labels"])
            if resp_mask.any():
                # === [KL_MEMEFF] memory-efficient KL via F.kl_div (no fp32 cast, no intermediate) ===
                base_logp = F.log_softmax(base_logits, dim=-1)
                ft_logp = F.log_softmax(ft_logits, dim=-1)
                token_kl = F.kl_div(
                    input=ft_logp, target=base_logp, log_target=True, reduction="none",
                ).sum(dim=-1)
                mask_f = resp_mask.float()
                denom = mask_f.sum().clamp_min(1.0)
                kls.append((token_kl.float() * mask_f).sum() / denom)
                # === [/KL_MEMEFF] ===
        self._response_idx_ft = _saved_resp_idx_ft
        self._response_idx_base = _saved_resp_idx_base
        if kls:
            return torch.stack(kls).mean().to(torch.float32 if not kls else kls[0].dtype)
        return torch.zeros((), device=ft_dev, dtype=torch.float32)
    # === [/SEQ_BACKWARD] ===

    def compute_loss(
        self,
        model: Any,
        inputs: dict[str, Any],
        return_outputs: bool = False,
        num_items_in_batch: Any = None,
    ) -> Any:
        labels = inputs["labels"]
        device = next(model.parameters()).device
        # Pre-compute response indices (used by the hooks during this step).
        if self._need_mu:
            self._response_idx_ft = self._response_positions_from_labels(
                labels, self._anchor_n_positions
            ).to(device)
            self._response_idx_base = self._response_idx_ft
        else:
            self._response_idx_ft = None
            self._response_idx_base = None

        # --- (1) Standard fine-tune forward (CE + capture h_ft on anchor) ---
        outputs = model(**inputs)
        loss_ce = outputs.loss
        loss_mu = torch.zeros((), device=loss_ce.device, dtype=loss_ce.dtype)

        # --- (2) Parallel base forward (no grad) for h_base + base logits ---
        run_base_correct = self._need_mu  # base CE-batch forward gives h_base
        if run_base_correct:
            # Make sure base model is on the same device as the FT model's
            # primary parameters (Trainer may have moved the FT model after
            # construction).
            ft_dev = next(model.parameters()).device
            # === [DUAL_GPU_EXT] move base inputs to base_dev; bring h_base back ===
            base_dev = next(self._base_model.parameters()).device
            with torch.no_grad():
                base_inputs = {
                    k: (v.to(base_dev) if torch.is_tensor(v) else v)
                    for k, v in inputs.items() if k != "labels"
                }
                _ = self._base_model(**base_inputs)
            h_ft = self._ft_hook.captured  # (B, n_pos, D) on ft_dev
            h_base = self._base_hook.captured  # (B, n_pos, D) on base_dev
            if h_ft is None or h_base is None:
                logger.warning("[Exp13B] Anchor capture returned None; skipping mu loss this step.")
            else:
                if h_base.device != ft_dev:
                    h_base = h_base.to(ft_dev)
                mean_ft = h_ft.float().mean(dim=0)  # (n_pos, D)
                mean_base = h_base.float().mean(dim=0)
                # Mean over batch already done; mean-squared across (n_pos, D)
                # gives a per-element MSE roughly on the same scale as CE.
                loss_mu = ((mean_ft - mean_base) ** 2).mean().to(loss_ce.dtype)

        # --- (3) Counterfactual KL on corruption batch(es) ---
        loss_kl = torch.zeros((), device=loss_ce.device, dtype=loss_ce.dtype)
        if self._need_kl:
            ft_dev = next(model.parameters()).device
            base_dev = next(self._base_model.parameters()).device
            # === [DUAL_GPU_EXT] no auto-merge; cross-device handled per-step below ===
            # Disable anchor-capture indices for the KL forwards: those run on
            # batches that may have a different sequence length, and we don't
            # need the captured hidden states for the KL loss. Snapshot so we
            # can restore before backward (else gradient checkpointing will
            # recompute the CE forward with a different hook code-path and
            # error out on mismatched saved-tensor counts).
            _saved_resp_idx_ft = self._response_idx_ft
            _saved_resp_idx_base = self._response_idx_base
            self._response_idx_ft = None
            self._response_idx_base = None
            kls: list[torch.Tensor] = []
            # For multi: pick ONE corruption type per step uniformly at random
            # (stochastic Monte-Carlo over the 4-type mean). This keeps the
            # per-step cost identical to single-corruption B2 while giving
            # the same expected gradient as averaging.
            if self._kl_corruption_mix == "multi" and len(self._corruption_types) > 1:
                # Deterministic round-robin keyed on step counter (more stable
                # than torch.rand for small step counts; ensures all 4 corruptions
                # get equal coverage over 375 steps).
                corr_iter = (
                    self._corruption_types[
                        self._step_counter % len(self._corruption_types)
                    ],
                )
            else:
                corr_iter = self._corruption_types
            for corr in corr_iter:
                corr_inputs = self._build_corruption_inputs(inputs, corr, ft_dev)
                if corr_inputs is None:
                    continue
                # === [DUAL_GPU_EXT] move base inputs to base_dev ===
                base_corr_inputs = {
                    k: (v.to(base_dev) if torch.is_tensor(v) else v)
                    for k, v in corr_inputs.items() if k != "labels"
                }
                with torch.no_grad():
                    base_out = self._base_model(**base_corr_inputs)
                ft_out = model(**{k: v for k, v in corr_inputs.items() if k != "labels"})
                base_logits = base_out.logits
                ft_logits = ft_out.logits
                # === [DUAL_GPU_EXT] bring base_logits to ft_dev for KL ===
                if base_logits.device != ft_dev:
                    base_logits = base_logits.to(ft_dev)
                resp_mask = self._response_mask_from_labels(corr_inputs["labels"])
                if resp_mask.any():
                    # === [KL_MEMEFF] memory-efficient KL via F.kl_div (no fp32 cast, no intermediate) ===
                    base_logp = F.log_softmax(base_logits, dim=-1)
                    ft_logp = F.log_softmax(ft_logits, dim=-1)
                    token_kl = F.kl_div(
                        input=ft_logp, target=base_logp, log_target=True, reduction="none",
                    ).sum(dim=-1)
                    mask_f = resp_mask.float()
                    denom = mask_f.sum().clamp_min(1.0)
                    kls.append((token_kl.float() * mask_f).sum() / denom)
                    # === [/KL_MEMEFF] ===
                else:
                    logger.warning(
                        f"[Exp13B] Empty response mask for corr={corr}; skipping."
                    )
            if kls:
                loss_kl = torch.stack(kls).mean().to(loss_ce.dtype)
            # Restore main-batch response indices so that gradient-checkpoint
            # recomputation of the CE forward uses the same hook code-path
            # (torch.gather) as the original forward.
            self._response_idx_ft = _saved_resp_idx_ft
            self._response_idx_base = _saved_resp_idx_base

        total = loss_ce + self._lambda_mu * loss_mu + self._lambda_kl * loss_kl

        # Periodic logging of the three components.
        self._step_counter += 1
        if self._step_counter % self._log_every == 0:
            logger.info(
                f"[Exp13B] step={self._step_counter} "
                f"L_CE={float(loss_ce.detach().item()):.4f} "
                f"L_mu={float(loss_mu.detach().item()):.6f} "
                f"L_KL={float(loss_kl.detach().item()):.6f} "
                f"total={float(total.detach().item()):.4f}"
            )

        if return_outputs:
            outputs.loss = total
            return total, outputs
        return total

    # ------------------------------------------------------------------
    # Blank-image batch construction
    # ------------------------------------------------------------------

    def _build_corruption_inputs(
        self,
        inputs: dict[str, Any],
        corruption: str,
        device: torch.device,
    ) -> dict[str, Any] | None:
        """Return a fresh inputs dict where the image content has been replaced
        according to ``corruption`` while keeping text/response unchanged
        (for blank/gaussian) OR using a pre-tokenized pool entry (for CF
        modes, where text necessarily differs because we are using a different
        sample whose image_grid_thw must match its own input_ids).
        """
        if corruption == "blank":
            return self._build_blank_image_inputs(inputs)
        if corruption == "gaussian":
            return self._build_gaussian_image_inputs(inputs)
        if corruption in {"same_cf", "cross_cf"}:
            pool = self._cf_pools.get(corruption, [])
            if not pool:
                logger.warning(f"[Exp13B] CF pool empty for {corruption}; skipping.")
                return None
            cursor = self._cf_pool_cursor.get(corruption, 0)
            entry = pool[cursor % len(pool)]
            self._cf_pool_cursor[corruption] = cursor + 1
            # Move to device.
            moved: dict[str, Any] = {}
            for k, v in entry.items():
                if isinstance(v, torch.Tensor):
                    moved[k] = v.to(device)
                else:
                    moved[k] = v
            return moved
        raise ValueError(f"Unknown corruption type: {corruption}")

    def _build_gaussian_image_inputs(self, inputs: dict[str, Any]) -> dict[str, Any]:
        """Replace ``pixel_values`` with N(0,1) of the same shape & dtype."""
        out = dict(inputs)
        pv = inputs.get("pixel_values")
        if isinstance(pv, torch.Tensor):
            gen = torch.Generator(device="cpu")
            gen.manual_seed(self._cf_seed + self._step_counter)
            noise = torch.randn(pv.shape, generator=gen)
            out["pixel_values"] = noise.to(dtype=pv.dtype, device=pv.device)
        return out

    def _build_cf_pools(self) -> None:
        """Pre-tokenize a small pool of same-domain and cross-domain CF
        batches, by re-using the existing canonical dataset + collator on
        (a) the training manifest (same-domain) and (b) the food AdaptLLM
        manifest (cross-domain). Each pool entry is a model_inputs dict on
        CPU with input_ids / attention_mask / pixel_values / image_grid_thw /
        labels.
        """
        from train_vlm_qwen_lora import (  # local import to avoid cycle issues
            LocalCanonicalVLMDataset as _LCDS,
            VLMTrainCollator as _VTC,
        )
        from diffing.methods.vlm_activation_difference_lens.data import (
            _load_image_from_path,  # noqa: F401  -- used in _cross_domain_records
        )

        # ----- same-domain pool: just resample from the same training manifest -----
        if "same_cf" in self._corruption_types:
            if self._cf_train_manifest is None:
                logger.warning("[Exp13B] No cf_train_manifest; same_cf pool will be empty.")
            else:
                ds = _LCDS(
                    self._cf_train_manifest,
                    max_samples=self._cf_pool_size,
                    seed=self._cf_seed + 1,  # different shuffle than main dataset
                )
                collator = _VTC(processor=self._processor)
                self._cf_pools["same_cf"] = self._collate_singles(ds, collator)
                logger.info(
                    f"[Exp13B] Built same_cf pool: {len(self._cf_pools['same_cf'])} entries"
                )

        # ----- cross-domain pool: load adaptllm_food (or configured key) -----
        if "cross_cf" in self._corruption_types:
            entries = self._cross_domain_records(self._cf_cross_domain_key, self._cf_pool_size)
            if not entries:
                logger.warning(
                    f"[Exp13B] Could not assemble cross-domain pool from "
                    f"{self._cf_cross_domain_key}"
                )
            else:
                self._cf_pools["cross_cf"] = entries
                logger.info(
                    f"[Exp13B] Built cross_cf pool: {len(entries)} entries"
                )

    def _collate_singles(self, ds: Any, collator: Any) -> list[dict[str, torch.Tensor]]:
        out: list[dict[str, torch.Tensor]] = []
        for i in range(len(ds)):
            try:
                batch = collator([ds[i]])
            except Exception as exc:
                logger.warning(f"[Exp13B] Skip CF pool item {i}: {exc}")
                continue
            cpu_batch = {
                k: (v.detach().cpu() if isinstance(v, torch.Tensor) else v)
                for k, v in batch.items()
            }
            out.append(cpu_batch)
        return out

    def _cross_domain_records(
        self, domain_key: str, n: int
    ) -> list[dict[str, torch.Tensor]]:
        """Load N records from the AdaptLLM domain's local JSON, build canonical
        messages, and run them through the collator.
        """
        from train_vlm_qwen_lora import (
            LocalCanonicalVLMDataset as _LCDS,  # noqa: F401  (kept for symmetry)
            VLMTrainCollator as _VTC,
        )
        from diffing.methods.vlm_activation_difference_lens.data import (
            _load_image_from_path,
        )

        cache_root = ROOT_DIR / ".cache" / domain_key
        image_cache_root = ROOT_DIR / ".cache" / f"{domain_key}_hf"
        json_path = cache_root / "image_caption_and_synthetic_task.json"
        if not json_path.exists():
            logger.warning(f"[Exp13B] Missing cross-domain JSON {json_path}")
            return []
        zips = sorted(
            p
            for p in image_cache_root.iterdir()
            if p.is_file() and (p.name == "images.zip" or p.name.startswith("images_"))
        )
        zip_paths = [str(p) for p in zips]

        with json_path.open(encoding="utf-8") as f:
            raw = json.load(f)
        rng = random.Random(self._cf_seed + 2)
        rng.shuffle(raw)

        # Build canonical messages records matching LocalCanonicalVLMDataset.
        canonical: list[dict[str, Any]] = []
        for rec in raw:
            if len(canonical) >= n:
                break
            images = rec.get("images") or []
            if not images:
                continue
            image_ref = images[0]
            try:
                image = _load_image_from_path(
                    image_ref, image_root=None, image_zip_paths=zip_paths
                )
            except Exception:
                continue
            if image is None:
                continue
            messages = rec.get("messages") or []
            if len(messages) < 2:
                continue
            user_text = ""
            assistant_text = ""
            for m in messages:
                role = str(m.get("role", "")).lower()
                content = m.get("content", "")
                if isinstance(content, list):
                    content = " ".join(
                        str(c.get("text", "")) for c in content if isinstance(c, dict)
                    )
                content = str(content).replace("<image>", "").strip()
                if role == "user" and not user_text:
                    user_text = content
                elif role == "assistant" and not assistant_text:
                    assistant_text = content
                if user_text and assistant_text:
                    break
            if not user_text or not assistant_text:
                continue
            prefix_messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": image},
                        {"type": "text", "text": user_text},
                    ],
                }
            ]
            full_messages = [
                prefix_messages[0],
                {
                    "role": "assistant",
                    "content": [{"type": "text", "text": assistant_text}],
                },
            ]
            canonical.append({
                "_prefix_messages": prefix_messages,
                "_full_messages": full_messages,
            })

        collator = _VTC(processor=self._processor)
        out: list[dict[str, torch.Tensor]] = []
        for rec in canonical:
            try:
                batch = collator([rec])
            except Exception as exc:
                logger.warning(f"[Exp13B] Skip cross CF item: {exc}")
                continue
            cpu_batch = {
                k: (v.detach().cpu() if isinstance(v, torch.Tensor) else v)
                for k, v in batch.items()
            }
            out.append(cpu_batch)
        return out

    def _build_blank_image_inputs(self, inputs: dict[str, Any]) -> dict[str, Any]:
        """Replace ``pixel_values`` with per-channel batch mean ("gray plate"),
        keeping ``input_ids`` / ``attention_mask`` / ``image_grid_thw`` /
        ``labels`` intact. The vision tower still runs, but the input image is
        uninformative.
        """
        blank = dict(inputs)
        if "pixel_values" in blank:
            pv = blank["pixel_values"]
            if pv is not None and isinstance(pv, torch.Tensor):
                # pixel_values shape for Qwen2.5-VL is (sum_patches, D).
                # Replace with the batch-mean vector broadcast across all patches.
                if pv.dim() == 2:
                    mean_vec = pv.float().mean(dim=0, keepdim=True)
                    blank["pixel_values"] = mean_vec.expand_as(pv).to(pv.dtype)
                else:
                    blank["pixel_values"] = torch.full_like(pv, float(pv.float().mean().item()))
        return blank


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Exp 13B: method-aligned LoRA trainer (mu-shift + counterfactual KL)."
    )
    parser.add_argument("--train-manifest", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--base-model-id", default="Qwen/Qwen2.5-VL-3B-Instruct")
    parser.add_argument("--processor-id", default="")
    parser.add_argument(
        "--method",
        choices=["pure_domain", "mu_shift", "cf_kl", "mu_shift_cf_kl"],
        default="mu_shift_cf_kl",
    )
    parser.add_argument("--lambda-mu", type=float, default=1.0)
    parser.add_argument("--lambda-kl", type=float, default=0.5)
    parser.add_argument("--anchor-layer", type=int, default=21)
    parser.add_argument("--anchor-n-positions", type=int, default=4)
    parser.add_argument(
        "--kl-corruption-mix",
        choices=["blank", "multi", "sameCF"],
        default="blank",
        help="Which image corruption(s) the KL anchor uses. 'blank' is the "
             "original B2; 'multi' averages KL over {blank, gaussian, "
             "same-domain CF, cross-domain CF}; 'sameCF' replaces blank "
             "with same-domain CF.",
    )
    parser.add_argument(
        "--cf-pool-size",
        type=int,
        default=64,
        help="Number of pre-tokenized corruption batches per type. The pool "
             "is cycled deterministically across training steps.",
    )
    parser.add_argument(
        "--cf-cross-domain-key",
        default="adaptllm_food",
        help="AdaptLLM cache key for cross-domain CF images.",
    )
    parser.add_argument("--max-train-samples", type=int, default=0)
    parser.add_argument("--max-train-steps", type=int, default=-1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-train-epochs", type=float, default=1.0)
    parser.add_argument("--per-device-train-batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--logging-steps", type=int, default=10)
    parser.add_argument("--save-steps", type=int, default=200)
    parser.add_argument("--save-total-limit", type=int, default=3)
    parser.add_argument("--dataloader-num-workers", type=int, default=2)
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--attn-implementation", default="sdpa")
    # === [DUAL_GPU_EXT] ===
    parser.add_argument(
        "--base-model-device", default="",
        help="Device to place the frozen base model on (e.g. 'cuda:1'). "
             "Empty -> mirror ft device (cuda:0 after CUDA_VISIBLE_DEVICES).",
    )
    # === [/DUAL_GPU_EXT] ===
    parser.add_argument("--lora-rank", type=int, default=64)
    parser.add_argument("--lora-alpha", type=int, default=128)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--resume-from-checkpoint", default="")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    _set_seed(args.seed)
    output_dir = Path(args.output_dir)
    _ensure_safe_output_dir(output_dir, resume_from_checkpoint=args.resume_from_checkpoint)

    processor_ref = args.processor_id.strip() or args.base_model_id
    processor = AutoProcessor.from_pretrained(
        _resolve_model_ref(processor_ref),
        trust_remote_code=True,
    )

    dataset = LocalCanonicalVLMDataset(
        args.train_manifest,
        max_samples=args.max_train_samples if args.max_train_samples > 0 else None,
        seed=args.seed,
    )
    logger.info(f"[Exp13B] Loaded {len(dataset)} training samples from {args.train_manifest}")

    dtype_name = "bfloat16" if args.bf16 or (not args.fp16) else "float16"
    # FT model (LoRA-wrapped)
    model = _build_model(
        base_model_id=args.base_model_id,
        dtype_name=dtype_name,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        attn_implementation=args.attn_implementation,
        gradient_checkpointing=args.gradient_checkpointing,
    )

    # Frozen base model (only loaded if any regularizer needs it).
    need_base = args.method in {"mu_shift", "cf_kl", "mu_shift_cf_kl"}
    base_model = None
    if need_base:
        torch_dtype = torch.bfloat16 if dtype_name in {"bfloat16", "bf16"} else torch.float16
        base_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            _resolve_model_ref(args.base_model_id),
            torch_dtype=torch_dtype,
            attn_implementation=args.attn_implementation,
            trust_remote_code=True,
        )
        # === [DUAL_GPU_EXT] ===
        # If --base-model-device is set, place the frozen base on that device
        # (e.g. cuda:1) so the two forwards run on separate GPUs. Otherwise
        # mirror the ft device (cuda:0 after CUDA_VISIBLE_DEVICES filtering).
        if args.base_model_device:
            target_dev = torch.device(args.base_model_device)
            logger.info(f"[Exp13B] Placing FROZEN base model on {target_dev} (dual-GPU mode)")
        else:
            target_dev = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
        base_model.to(target_dev)
        base_model.eval()
        # === [/DUAL_GPU_EXT] ===

    # === [DUAL_GPU_DP_FIX] ===
    # If --base-model-device is set (dual-GPU mode), trick HF Trainer into
    # thinking only 1 GPU is visible so it doesn't wrap ft model in DataParallel
    # (which clobbers our manual base-on-cuda:1 placement). The base model
    # remains accessible via tensor.to('cuda:1') since CUDA_VISIBLE_DEVICES is
    # still 0,1 at the driver level -- we only hide device_count from HF.
    if args.base_model_device and args.base_model_device != "cuda:0":
        _real_device_count = torch.cuda.device_count
        torch.cuda.device_count = lambda: 1  # noqa: E731
        logger.info(
            f"[Exp13B] Dual-GPU mode: device_count() hidden to 1 (ft on cuda:0, "
            f"base on {args.base_model_device}). Real device count = "
            f"{_real_device_count()}"
        )
    # === [/DUAL_GPU_DP_FIX] ===

    training_args_kwargs: dict[str, Any] = dict(
        output_dir=str(output_dir),
        num_train_epochs=args.num_train_epochs,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        dataloader_num_workers=args.dataloader_num_workers,
        bf16=bool(args.bf16 and not args.fp16),
        fp16=bool(args.fp16),
        report_to=[],
        remove_unused_columns=False,
        dataloader_pin_memory=True,
    )
    if args.max_train_steps and args.max_train_steps > 0:
        training_args_kwargs["max_steps"] = int(args.max_train_steps)
        # When max_steps is set, num_train_epochs is ignored by HF Trainer.

    training_args = TrainingArguments(**training_args_kwargs)

    if args.method == "pure_domain":
        # Sanity: behave like the canonical trainer (no extra losses).
        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=dataset,
            data_collator=VLMTrainCollator(processor=processor),
        )
    else:
        trainer = MethodAlignedTrainer(
            model=model,
            args=training_args,
            train_dataset=dataset,
            data_collator=VLMTrainCollator(processor=processor),
            base_model=base_model,
            method=args.method,
            lambda_mu=args.lambda_mu,
            lambda_kl=args.lambda_kl,
            anchor_layer=args.anchor_layer,
            anchor_n_positions=args.anchor_n_positions,
            processor=processor,
            log_every=args.logging_steps,
            kl_corruption_mix=args.kl_corruption_mix,
            cf_pool_size=args.cf_pool_size,
            cf_train_manifest=args.train_manifest,
            cf_cross_domain_key=args.cf_cross_domain_key,
            cf_seed=args.seed,
        )

    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint or None)

    trainer.save_model(str(output_dir))
    processor.save_pretrained(str(output_dir))

    summary = {
        "base_model_id": _portable_model_ref(args.base_model_id),
        "processor_id": _portable_model_ref(processor_ref),
        "train_manifest": _to_portable_path_str(args.train_manifest),
        "num_train_samples": len(dataset),
        "seed": args.seed,
        "num_train_epochs": args.num_train_epochs,
        "max_train_steps": int(args.max_train_steps) if args.max_train_steps and args.max_train_steps > 0 else None,
        "per_device_train_batch_size": args.per_device_train_batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "learning_rate": args.learning_rate,
        "lora_rank": args.lora_rank,
        "lora_alpha": args.lora_alpha,
        "lora_dropout": args.lora_dropout,
        "gradient_checkpointing": args.gradient_checkpointing,
        "method": args.method,
        "lambda_mu": args.lambda_mu,
        "lambda_kl": args.lambda_kl,
        "anchor_layer": args.anchor_layer,
        "anchor_n_positions": args.anchor_n_positions,
        "kl_corruption_mix": args.kl_corruption_mix,
        "cf_pool_size": args.cf_pool_size,
        "cf_cross_domain_key": args.cf_cross_domain_key,
    }
    with (output_dir / "training_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    logger.info(f"[Exp13B] Finished training ({args.method}). Adapter saved to {output_dir}")


if __name__ == "__main__":
    main()
