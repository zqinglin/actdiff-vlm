"""Experiment 13C: fiber localization of the anchor shift ‖delta‖.

For each adapter in:
  * pure_domain (exp13a)
  * generic_mixing_1:1 (exp13a)
  * mu_shift (exp13b B1)
  * cf_kl (exp13b B2)
  * mu_shift_cf_kl (B1+B2)

and each input condition in:
  * correct_image
  * blank_image
  * gaussian_noise
  * same_domain_counterfactual_image (a different image from THIS adapter's
    underlying training domain -- biomed for medical)
  * cross_domain_counterfactual_image (an image from a DIFFERENT AdaptLLM
    domain -- here adaptllm_food)

we measure the per-condition anchor shift

    delta_{adapter, cond} = E_x[ h_ft(x; layer=21, pos=0) ]
                          - E_x[ h_base(x; layer=21, pos=0) ]

where the position is the **first response token** (right after the assistant
turn starts; assistant_positions[0] from prepare_vlm_example). N_samples = 64
generic-eval samples (same manifest as Exp11/Exp13B used).

Output:
  results_vlm_exp13c/fiber_localization.csv
  docs/EMNLP-paper/paper/figures/fig_4_4_fiber_localization.png

Run from repo root, vlmeval env. 0 API calls -- pure local activation capture.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from loguru import logger

ROOT_DIR = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT_DIR / "scripts"
SRC_DIR = ROOT_DIR / "src"
for p in (SCRIPTS_DIR, SRC_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from diffing.methods.vlm_activation_difference_lens.data import (  # noqa: E402
    PreparedVLMExample,
    VLMSample,
    apply_vlm_cross_dataset_counterfactual,
    apply_vlm_probe_condition,
    apply_vlm_same_dataset_counterfactual,
    load_vlm_samples,
    prepare_vlm_example,
)
from diffing.methods.vlm_activation_difference_lens.method import (  # noqa: E402
    _load_hf_vlm_model,
    _load_processor,
)


# ---------------------------------------------------------------------------
# Adapter / condition definitions
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AdapterSpec:
    name: str
    adapter_dir: Path  # contains adapter_model.safetensors


def _adapters_for_medical(root: Path) -> list[AdapterSpec]:
    return [
        AdapterSpec(
            "pure_domain",
            root
            / "results_vlm_exp13a_paper/train/fixed_budget_mixing/pure_domain/size_20000",
        ),
        AdapterSpec(
            "generic_mixing_1_to_1",
            root
            / "results_vlm_exp13a_paper/train/fixed_budget_mixing/domain_plus_generic_1_to_1/size_20000",
        ),
        AdapterSpec(
            "mu_shift",
            root / "results_vlm_exp13b_paper/medical/mu_shift/train",
        ),
        AdapterSpec(
            "cf_kl",
            root / "results_vlm_exp13b_paper/medical/cf_kl/train",
        ),
        AdapterSpec(
            "mu_shift_cf_kl",
            root / "results_vlm_exp13b_paper/medical/mu_shift_cf_kl/train",
        ),
    ]


CONDITIONS = [
    "correct_image",
    "blank_image",
    "gaussian_noise",
    "same_domain_counterfactual_image",
    "cross_domain_counterfactual_image",
]


BASE_MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"
ANCHOR_LAYER = 21


# ---------------------------------------------------------------------------
# Sample sourcing
# ---------------------------------------------------------------------------


def _load_generic_samples(root: Path, n: int, seed: int) -> list[VLMSample]:
    manifest = (
        root
        / ".cache/exp9_exp10/matrices/medical/shared_eval/generic_eval_manifest.json"
    )
    return load_vlm_samples(
        {
            "id": "local/generic_manifest",
            "local_json_path": str(manifest),
            "messages_column": "messages",
        },
        split="train",
        max_samples=n * 2,
        seed=seed,
        messages_column="messages",
    )[:n]


def _load_adaptllm_samples(root: Path, domain_key: str, n: int, seed: int) -> list[VLMSample]:
    """Load raw samples from an AdaptLLM domain (food / remote_sensing / biomed).

    Returns a pool of n samples used as a replacement-image source.
    """
    cache_dir = root / ".cache" / domain_key
    image_cache_dir = root / ".cache" / f"{domain_key}_hf"
    local_json_path = cache_dir / "image_caption_and_synthetic_task.json"
    zip_paths = sorted(
        p
        for p in image_cache_dir.iterdir()
        if p.is_file() and (p.name == "images.zip" or p.name.startswith("images_"))
    )
    image_zips = ",".join(str(p) for p in zip_paths) if zip_paths else ""
    return load_vlm_samples(
        {
            "id": f"local/{domain_key}",
            "local_json_path": str(local_json_path),
            "image_zip_paths": image_zips,
            "messages_column": "messages",
            "is_chat": True,
        },
        split="train",
        max_samples=n * 4,
        seed=seed,
        messages_column="messages",
    )[: n * 2]


def _build_condition_samples(
    *,
    base_samples: list[VLMSample],
    same_pool: list[VLMSample],
    cross_pool: list[VLMSample],
    seed: int,
) -> dict[str, list[VLMSample]]:
    n = len(base_samples)
    out: dict[str, list[VLMSample]] = {}
    out["correct_image"] = base_samples
    out["blank_image"] = apply_vlm_probe_condition(base_samples, condition="blank_image", seed=seed)
    out["gaussian_noise"] = apply_vlm_probe_condition(
        base_samples, condition="gaussian_noise", seed=seed
    )
    # Same-domain CF: pool is biomed; we permute its first n entries and use
    # those as replacement images for base_samples (text held fixed).
    biomed_anchor = list(same_pool[:n])
    if len(biomed_anchor) < n:
        # If we don't have enough biomed samples, recycle.
        biomed_anchor = (biomed_anchor * ((n // len(biomed_anchor)) + 1))[:n]
    # Replacement images: use biomed images one-to-one with base_samples.
    from diffing.methods.vlm_activation_difference_lens.data import (
        apply_vlm_replacement_images,
    )

    out["same_domain_counterfactual_image"] = apply_vlm_replacement_images(
        base_samples,
        replacement_images=[s.image for s in biomed_anchor],
        condition_name="same_domain_counterfactual_image",
    )
    out["cross_domain_counterfactual_image"] = apply_vlm_cross_dataset_counterfactual(
        base_samples,
        replacement_pool=cross_pool,
        seed=seed,
        condition_name="cross_domain_counterfactual_image",
    )
    return out


# ---------------------------------------------------------------------------
# Hook + forward
# ---------------------------------------------------------------------------


def _language_layers(qwen_model: Any) -> Any:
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
    raise AttributeError("Cannot locate decoder layers")


def _peft_base_qwen(model: Any) -> Any:
    base = model
    for _ in range(4):
        next_layer = getattr(base, "base_model", None)
        if next_layer is None:
            break
        base = next_layer
        inner = getattr(base, "model", None)
        if inner is not None and inner.__class__.__name__.startswith("Qwen2"):
            return inner
    inner = getattr(base, "model", None)
    if inner is not None and inner.__class__.__name__.startswith("Qwen2"):
        return inner
    return base


class _AnchorCapture:
    def __init__(self) -> None:
        self.captured: torch.Tensor | None = None
        self.pos: int = 0

    def hook(self, module: Any, inputs: Any, output: Any) -> Any:
        hs = output[0] if isinstance(output, (tuple, list)) else output
        # hs: (1, T, D). Capture the row at self.pos.
        self.captured = hs[:, self.pos : self.pos + 1, :].detach().float().cpu()
        return output


def _mean_anchor_hidden(
    model: Any,
    examples: list[PreparedVLMExample],
    layer_idx: int,
    device: torch.device,
) -> tuple[torch.Tensor, int]:
    """Return (mean hidden state at layer L, P=assistant_positions[0]) over examples,
    and the number of successful samples."""
    qwen = _peft_base_qwen(model)
    layers = _language_layers(qwen)
    layer = layers[layer_idx]
    cap = _AnchorCapture()
    handle = layer.register_forward_hook(cap.hook)
    accum: torch.Tensor | None = None
    n_ok = 0
    try:
        for ex in examples:
            cap.pos = int(ex.assistant_positions[0])
            inputs = {
                k: (v.to(device) if isinstance(v, torch.Tensor) else v)
                for k, v in ex.inputs.items()
            }
            with torch.no_grad():
                model(**inputs)
            if cap.captured is None:
                continue
            row = cap.captured.squeeze(0).squeeze(0).float()  # (D,)
            accum = row.clone() if accum is None else accum + row
            n_ok += 1
    finally:
        handle.remove()
    if accum is None or n_ok == 0:
        raise RuntimeError("No anchor capture succeeded")
    return accum / float(n_ok), n_ok


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root-dir", type=Path, default=ROOT_DIR)
    parser.add_argument("--output-dir", type=Path, default=ROOT_DIR / "results_vlm_exp13c")
    parser.add_argument("--figure-path", type=Path,
                        default=ROOT_DIR / "docs/EMNLP-paper/paper/figures/fig_4_4_fiber_localization.png")
    parser.add_argument("--n-samples", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--anchor-layer", type=int, default=ANCHOR_LAYER)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--same-domain-key", default="adaptllm_biomed",
                        help="AdaptLLM cache key used for same-domain CF images.")
    parser.add_argument("--cross-domain-key", default="adaptllm_food",
                        help="AdaptLLM cache key used for cross-domain CF images.")
    args = parser.parse_args()

    root = args.root_dir.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.figure_path.parent.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device)
    torch_dtype = torch.bfloat16 if args.dtype in {"bfloat16", "bf16"} else torch.float16

    processor = _load_processor(BASE_MODEL_ID, BASE_MODEL_ID)

    logger.info("[Exp13C] Loading {} generic-eval samples", args.n_samples)
    base_samples = _load_generic_samples(root, args.n_samples, args.seed)
    logger.info("[Exp13C] Generic raw pool: {}", len(base_samples))

    logger.info("[Exp13C] Loading same-domain pool: {}", args.same_domain_key)
    same_pool = _load_adaptllm_samples(root, args.same_domain_key, args.n_samples, args.seed)
    logger.info("[Exp13C] Same-domain pool: {}", len(same_pool))

    logger.info("[Exp13C] Loading cross-domain pool: {}", args.cross_domain_key)
    cross_pool = _load_adaptllm_samples(root, args.cross_domain_key, args.n_samples, args.seed)
    logger.info("[Exp13C] Cross-domain pool: {}", len(cross_pool))

    cond_samples = _build_condition_samples(
        base_samples=base_samples,
        same_pool=same_pool,
        cross_pool=cross_pool,
        seed=args.seed,
    )

    # Prepare examples per condition (same input_ids/text across conditions for
    # a given base sample index; only image content differs).
    cond_examples: dict[str, list[PreparedVLMExample]] = {}
    for cond in CONDITIONS:
        prepared: list[PreparedVLMExample] = []
        for s in cond_samples[cond]:
            ex = prepare_vlm_example(s, processor=processor, n_positions=1, device=torch.device("cpu"))
            if ex is not None:
                prepared.append(ex)
        cond_examples[cond] = prepared
        logger.info("[Exp13C] {}: prepared {} examples", cond, len(prepared))

    # Align by min length across conditions (same as exp11 does).
    min_n = min(len(v) for v in cond_examples.values())
    cond_examples = {k: v[:min_n] for k, v in cond_examples.items()}
    logger.info("[Exp13C] Aligned per-condition example count: {}", min_n)

    # ---- 1) Compute base means per condition (once; reused for every adapter) ----
    logger.info("[Exp13C] Loading frozen base model {}", BASE_MODEL_ID)
    from transformers import Qwen2_5_VLForConditionalGeneration

    base_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        BASE_MODEL_ID,
        torch_dtype=torch_dtype,
        attn_implementation="sdpa",
        trust_remote_code=True,
    ).to(device)
    base_model.eval()

    base_means: dict[str, torch.Tensor] = {}
    for cond in CONDITIONS:
        m, n_ok = _mean_anchor_hidden(base_model, cond_examples[cond], args.anchor_layer, device)
        base_means[cond] = m
        logger.info("[Exp13C] base mean cond={} ‖m‖={:.4f} (n={})", cond, float(m.norm()), n_ok)

    # Free base model before loading PEFT-wrapped variants.
    del base_model
    gc.collect()
    torch.cuda.empty_cache()

    # ---- 2) For each adapter, load PEFT and compute ft means per condition ----
    rows: list[dict[str, Any]] = []
    adapters = _adapters_for_medical(root)
    for spec in adapters:
        logger.info("[Exp13C] === Adapter {} ===", spec.name)
        ft_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            BASE_MODEL_ID,
            torch_dtype=torch_dtype,
            attn_implementation="sdpa",
            trust_remote_code=True,
        ).to(device)
        from peft import PeftModel

        ft_model = PeftModel.from_pretrained(ft_model, str(spec.adapter_dir))
        ft_model.eval()
        for cond in CONDITIONS:
            ft_mean, n_ok = _mean_anchor_hidden(
                ft_model, cond_examples[cond], args.anchor_layer, device
            )
            delta = ft_mean - base_means[cond]
            shift = float(delta.norm())
            rows.append({
                "adapter": spec.name,
                "condition": cond,
                "n_samples": n_ok,
                "anchor_shift_norm": shift,
            })
            logger.info("[Exp13C] {} | {} ‖delta‖={:.4f} (n={})", spec.name, cond, shift, n_ok)
        del ft_model
        gc.collect()
        torch.cuda.empty_cache()

    df = pd.DataFrame(rows)
    out_csv = args.output_dir / "fiber_localization.csv"
    df.to_csv(out_csv, index=False)
    logger.info("[Exp13C] Wrote {}", out_csv)

    # ---- 3) Heatmap ----
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pivot = df.pivot(index="adapter", columns="condition", values="anchor_shift_norm")
    # Order rows/cols deterministically.
    row_order = [s.name for s in adapters]
    pivot = pivot.reindex(row_order)[CONDITIONS]
    fig, ax = plt.subplots(figsize=(8.5, 4.0))
    vmax = float(pivot.values.max())
    im = ax.imshow(pivot.values, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(CONDITIONS)))
    ax.set_xticklabels([c.replace("_image", "") for c in CONDITIONS], rotation=20, ha="right")
    ax.set_yticks(range(len(row_order)))
    ax.set_yticklabels(row_order)
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            v = pivot.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                    color="black" if abs(v) < 0.6 * vmax else "white", fontsize=9)
    ax.set_title(f"Exp 13C: anchor shift ‖delta‖ at L={args.anchor_layer}, P=0\n"
                 f"(N={min_n} generic-eval samples per cell)")
    fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02, label="‖delta‖")
    fig.tight_layout()
    fig.savefig(args.figure_path, dpi=200)
    fig.savefig(args.figure_path.with_suffix(".pdf"))
    logger.info("[Exp13C] Wrote {}", args.figure_path)

    print(pivot.round(3).to_string())


if __name__ == "__main__":
    main()
