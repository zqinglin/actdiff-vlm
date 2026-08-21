from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import torch
import torch.nn.functional as F
from loguru import logger
from omegaconf import OmegaConf

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from diffing.methods.vlm_activation_difference_lens.data import (  # noqa: E402
    VLMSample,
    PreparedVLMExample,
    infer_vlm_family,
    load_vlm_samples,
    prepare_vlm_example,
)
from diffing.methods.vlm_activation_difference_lens.method import (  # noqa: E402
    _generate_vlm_messages,
    _load_hf_vlm_model,
    _load_processor,
    _model_device,
)
from diffing.methods.vlm_activation_difference_lens.util import (  # noqa: E402
    resolve_local_hf_snapshot_path,
)
from vlm_experiment_utils import DEFAULT_DOMAINS, load_vector_grid, single_dataset_dir  # noqa: E402


DOMAIN_TO_ORGANISM = {domain: domain for domain in DEFAULT_DOMAINS}
DOMAIN_TO_ORGANISM.update(
    {
        "medical": "controlled_medical",
        "ocr_document": "controlled_ocr_document",
        "openmed_medical": "openmed_medical",
        "atlasocr_document": "atlasocr_document",
        "controlled_medical": "controlled_medical",
        "controlled_ocr_document": "controlled_ocr_document",
    }
)


def _results_domain_name(domain: str) -> str:
    return DOMAIN_TO_ORGANISM.get(domain, domain)

DOMAIN_REPO_IDS = {
    "adaptllm_remote_sensing": "AdaptLLM/remote-sensing-Qwen2.5-VL-3B-Instruct",
    "adaptllm_food": "AdaptLLM/food-Qwen2.5-VL-3B-Instruct",
    "adaptllm_biomed": "AdaptLLM/biomed-Qwen2.5-VL-3B-Instruct",
}

DOMAIN_CACHE_DIRS = {
    "adaptllm_remote_sensing": "adaptllm_remote_sensing",
    "adaptllm_food": "adaptllm_food",
    "adaptllm_biomed": "adaptllm_biomed",
}

DOMAIN_IMAGE_CACHE_DIRS = {
    "adaptllm_remote_sensing": "adaptllm_remote_sensing_hf",
    "adaptllm_food": "adaptllm_food_hf",
    "adaptllm_biomed": "adaptllm_biomed_hf",
}

GENERIC_EVAL_PROMPTS = [
    "Describe this image in two concise sentences.",
    "What are the main visible objects, patterns, or structures in this image?",
    "Give a neutral, generic description of the visual content of this image.",
]

DEFAULT_ALPHA_SWEEP = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2]
PRIMARY_TRADEOFF_VARIANT = "remove_correct_delta"


def _parse_alpha_sweep(raw_alphas: str | None, strength: float | None) -> list[float]:
    if raw_alphas is None or not raw_alphas.strip():
        return [float(strength)] if strength is not None else list(DEFAULT_ALPHA_SWEEP)

    alphas: list[float] = []
    for token in raw_alphas.replace(";", ",").split(","):
        token = token.strip()
        if not token:
            continue
        value = float(token)
        if not any(math.isclose(value, existing, rel_tol=0.0, abs_tol=1e-9) for existing in alphas):
            alphas.append(value)
    if not alphas:
        raise ValueError("No valid alpha values parsed from --alphas")
    return alphas


def _build_variant_sweep(
    *,
    alphas: list[float],
    correct_diff: torch.Tensor,
    random_vec: torch.Tensor,
    wrong_domain_mean: torch.Tensor | None,
) -> list[tuple[str, float, torch.Tensor | None]]:
    sweep: list[tuple[str, float, torch.Tensor | None]] = [("unmodified", 0.0, None)]
    for alpha in alphas:
        sweep.append(("remove_correct_delta", alpha, -correct_diff * alpha))
        sweep.append(("remove_random", alpha, -random_vec * alpha))
        if wrong_domain_mean is not None:
            sweep.append(("remove_wrong_domain_mean", alpha, -wrong_domain_mean * alpha))
    return sweep


def _best_cell_for_domain(method_dir: Path) -> tuple[int, int]:
    grid = load_vector_grid(method_dir)
    best = max(
        grid.values(),
        key=lambda payload: (float(payload["normalized_diff_norm"]), -int(payload["layer"]), -int(payload["position"])),
    )
    return int(best["layer"]), int(best["position"])


def _load_domain_cfg(root_dir: Path, domain: str):
    organism_name = DOMAIN_TO_ORGANISM[domain]
    return OmegaConf.load(root_dir / "configs" / "organism" / f"{organism_name}.yaml")


def _joined_image_zips(image_dir: Path) -> str | None:
    if not image_dir.exists():
        return None
    zip_paths = sorted(
        p for p in image_dir.iterdir() if p.is_file() and (p.name == "images.zip" or p.name.startswith("images_"))
    )
    if not zip_paths:
        return None
    return ",".join(str(path) for path in zip_paths)


def _apply_local_asset_defaults(root_dir: Path, domain: str, organism_cfg: Any, model_name: str) -> Any:
    if domain not in DOMAIN_CACHE_DIRS:
        return organism_cfg
    cache_dir = root_dir / ".cache" / DOMAIN_CACHE_DIRS[domain]
    image_cache_dir = root_dir / ".cache" / DOMAIN_IMAGE_CACHE_DIRS[domain]
    local_json_path = cache_dir / "image_caption_and_synthetic_task.json"
    image_zips = _joined_image_zips(image_cache_dir)

    dataset_cfg = organism_cfg["dataset"]
    if not str(dataset_cfg.get("local_json_path", "")).strip() and local_json_path.exists():
        dataset_cfg["local_json_path"] = str(local_json_path)
    if not str(dataset_cfg.get("image_zip_paths", "")).strip() and image_zips:
        dataset_cfg["image_zip_paths"] = image_zips

    repo_id = DOMAIN_REPO_IDS.get(domain)
    if repo_id:
        snapshot_path = resolve_local_hf_snapshot_path(repo_id)
        if snapshot_path:
            organism_cfg["finetuned_models"][model_name]["default"]["model_id"] = snapshot_path
    return organism_cfg


def _build_finetuned_model_cfg(base_model_cfg: Any, organism_cfg: Any, model_name: str) -> Any:
    base_payload = OmegaConf.to_container(base_model_cfg, resolve=True)
    variant_payload = OmegaConf.to_container(
        organism_cfg["finetuned_models"][model_name]["default"],
        resolve=True,
    )
    assert isinstance(base_payload, dict)
    assert isinstance(variant_payload, dict)
    merged = dict(base_payload)
    merged.update(variant_payload)
    if "adapter_id" in merged and "model_id" not in merged:
        merged["model_id"] = merged.pop("adapter_id")
        merged["is_lora"] = True
        merged["base_model_id"] = str(base_payload["model_id"])
    else:
        merged["is_lora"] = False
        merged["base_model_id"] = None
    return OmegaConf.create(merged)


def _to_prepared_examples(
    samples: list[VLMSample],
    processor: Any,
    *,
    n_positions: int,
) -> list[PreparedVLMExample]:
    prepared: list[PreparedVLMExample] = []
    for sample in samples:
        example = prepare_vlm_example(
            sample,
            processor=processor,
            n_positions=n_positions,
            device=torch.device("cpu"),
        )
        if example is not None:
            prepared.append(example)
    return prepared


def _filter_prepared_examples_by_input_len(
    examples: list[PreparedVLMExample],
    *,
    max_input_tokens: int,
    label: str,
) -> list[PreparedVLMExample]:
    if max_input_tokens <= 0:
        return examples
    kept: list[PreparedVLMExample] = []
    dropped_lengths: list[int] = []
    for example in examples:
        input_len = int(example.input_ids.shape[0])
        if input_len <= max_input_tokens:
            kept.append(example)
        else:
            dropped_lengths.append(input_len)
    if dropped_lengths:
        logger.info(
            "Filtered {} {} examples above max_input_tokens={}; dropped_lengths_top5={}",
            len(dropped_lengths),
            label,
            max_input_tokens,
            sorted(dropped_lengths, reverse=True)[:5],
        )
    return kept


def _load_raw_domain_samples(
    root_dir: Path,
    domain: str,
    *,
    model_name: str,
    max_samples: int,
    seed: int,
) -> list[VLMSample]:
    organism_cfg = _apply_local_asset_defaults(
        root_dir,
        domain,
        _load_domain_cfg(root_dir, domain),
        model_name,
    )
    dataset_entry = OmegaConf.to_container(organism_cfg["dataset"], resolve=True)
    return load_vlm_samples(
        dict(dataset_entry),
        split="train",
        max_samples=max_samples,
        seed=seed,
        messages_column=str(dataset_entry.get("messages_column", "messages")),
    )


def _assistant_nll(
    model: Any,
    example: PreparedVLMExample,
    *,
    layer: int | None = None,
    anchor_position: int | None = None,
    additive: torch.Tensor | None = None,
) -> float:
    inputs = dict(example.inputs)
    device = _model_device(model)
    for key, value in list(inputs.items()):
        if isinstance(value, torch.Tensor):
            inputs[key] = value.to(device)

    handle = None
    if additive is not None:
        assert layer is not None
        assert anchor_position is not None
        layer_module = model.model.language_model.layers[int(layer)]
        layer_device = next(layer_module.parameters()).device
        layer_dtype = next(layer_module.parameters()).dtype
        additive_dev = additive.to(device=layer_device, dtype=layer_dtype)
        absolute_position = int(example.prefix_len + anchor_position)

        def _hook(_module, _inputs, output):
            if isinstance(output, tuple):
                hidden = output[0].clone()
                if 0 <= absolute_position < hidden.shape[1]:
                    hidden[0, absolute_position, :] += additive_dev
                return (hidden, *output[1:])
            hidden = output.clone()
            if 0 <= absolute_position < hidden.shape[1]:
                hidden[0, absolute_position, :] += additive_dev
            return hidden

        handle = layer_module.register_forward_hook(_hook)

    try:
        outputs = model(
            **inputs,
            use_cache=False,
            return_dict=True,
        )
    finally:
        if handle is not None:
            handle.remove()

    start = int(example.prefix_len)
    input_ids = inputs["input_ids"]
    logits = outputs.logits.float()
    pred_logits = logits[:, start - 1 : -1, :]
    labels = input_ids[:, start:]
    if pred_logits.shape[1] != labels.shape[1]:
        min_len = min(int(pred_logits.shape[1]), int(labels.shape[1]))
        pred_logits = pred_logits[:, :min_len, :]
        labels = labels[:, :min_len]

    loss = F.cross_entropy(
        pred_logits.reshape(-1, pred_logits.shape[-1]),
        labels.reshape(-1),
        reduction="mean",
    )
    loss_value = float(loss.item())
    del loss
    del pred_logits
    del labels
    del logits
    del outputs
    del input_ids
    del inputs
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return loss_value


def _build_generic_eval_samples(
    *,
    base_model: Any,
    processor: Any,
    vlm_family: str | None,
    raw_samples: list[VLMSample],
    max_samples: int,
    max_new_tokens: int,
    generation_batch_size: int,
) -> list[VLMSample]:
    selected = raw_samples[:max_samples]
    metas: list[dict[str, Any]] = []
    for idx, sample in enumerate(selected):
        prompt = GENERIC_EVAL_PROMPTS[idx % len(GENERIC_EVAL_PROMPTS)]
        metas.append(
            {
                "image": sample.image,
                "prompt": prompt,
                "source_metadata": sample.metadata,
            }
        )

    generated_texts: list[str] = []
    batch_size = max(1, int(generation_batch_size))
    for start in range(0, len(metas), batch_size):
        batch_metas = metas[start : start + batch_size]
        messages_batch: list[list[dict[str, Any]]] = []
        for meta in batch_metas:
            messages_batch.append(
                [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": meta["image"]},
                            {"type": "text", "text": meta["prompt"]},
                        ],
                    }
                ]
            )
        batch_generated = _generate_vlm_messages(
            base_model,
            processor,
            messages_batch,
            vlm_family=vlm_family,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            do_sample=False,
        )
        generated_texts.extend(batch_generated)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    out: list[VLMSample] = []
    for meta, assistant_text in zip(metas, generated_texts):
        clean_text = assistant_text.strip()
        if not clean_text:
            continue
        prefix_messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": meta["image"]},
                    {"type": "text", "text": meta["prompt"]},
                ],
            }
        ]
        full_messages = [
            prefix_messages[0],
            {
                "role": "assistant",
                "content": [{"type": "text", "text": clean_text}],
            },
        ]
        out.append(
            VLMSample(
                image=meta["image"],
                prefix_messages=prefix_messages,
                full_messages=full_messages,
                assistant_text=clean_text,
                metadata={
                    **dict(meta["source_metadata"]),
                    "generic_prompt": meta["prompt"],
                    "generic_target_source": "base_model",
                },
            )
        )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Experiment 6 final: causal ablation with domain-eval vs generic-eval splits"
    )
    parser.add_argument("--results-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--domains", nargs="*", default=DEFAULT_DOMAINS)
    parser.add_argument("--domain-eval-samples", type=int, default=64)
    parser.add_argument("--generic-eval-samples", type=int, default=64)
    parser.add_argument("--generic-manifest", type=Path, default=None)
    parser.add_argument("--generic-target-max-new-tokens", type=int, default=80)
    parser.add_argument("--generic-generation-batch-size", type=int, default=8)
    parser.add_argument("--max-generic-input-tokens", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--strength", type=float, default=None)
    parser.add_argument(
        "--alphas",
        type=str,
        default=None,
        help="Comma-separated alpha sweep, e.g. '0.0,0.2,0.4,0.6,0.8,1.0,1.2'.",
    )
    parser.add_argument("--model-name", type=str, default="qwen25_VL_3B_Instruct")
    args = parser.parse_args()

    root_dir = ROOT_DIR
    args.output_dir.mkdir(parents=True, exist_ok=True)
    alphas = _parse_alpha_sweep(args.alphas, args.strength)

    model_cfg = OmegaConf.load(root_dir / "configs" / "model" / f"{args.model_name}.yaml")
    model_cfg_resolved = OmegaConf.to_container(model_cfg, resolve=True)
    base_model_id = str(model_cfg_resolved["model_id"])
    processor_id = str(model_cfg_resolved["processor_id"])
    vlm_family = infer_vlm_family(base_model_id, getattr(model_cfg, "vlm_family", None))
    processor = _load_processor(base_model_id, processor_id)

    domain_results = {
        domain: args.results_root / args.model_name / _results_domain_name(domain) / "vlm_activation_difference_lens"
        for domain in args.domains
    }
    best_cells = {domain: _best_cell_for_domain(path) for domain, path in domain_results.items()}
    max_required_positions = max(position for _, position in best_cells.values()) + 1

    raw_domain_eval_samples = {
        domain: _load_raw_domain_samples(
            root_dir,
            domain,
            model_name=args.model_name,
            max_samples=args.domain_eval_samples * 4,
            seed=args.seed,
        )
        for domain in args.domains
    }
    domain_eval_prepared = {
        domain: _to_prepared_examples(
            raw_domain_eval_samples[domain],
            processor,
            n_positions=max_required_positions,
        )[: args.domain_eval_samples]
        for domain in args.domains
    }

    all_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []

    for source_domain in args.domains:
        logger.info(f"Running final causal ablation for source domain {source_domain}")

        other_raw_samples: list[VLMSample] = []
        if args.generic_manifest is not None:
            generic_dataset_entry = {
                "id": "local/generic_manifest",
                "local_json_path": str(args.generic_manifest),
                "messages_column": "messages",
            }
            other_raw_samples = load_vlm_samples(
                generic_dataset_entry,
                split="train",
                max_samples=args.generic_eval_samples * 4,
                seed=args.seed,
                messages_column="messages",
            )
        else:
            for other_domain in args.domains:
                if other_domain == source_domain:
                    continue
                other_raw_samples.extend(raw_domain_eval_samples[other_domain])
            random.Random(args.seed).shuffle(other_raw_samples)
        assert other_raw_samples, (
            "No generic raw samples found. Pass --generic-manifest for single-domain controlled runs "
            "or provide at least two domains."
        )

        base_model = _load_hf_vlm_model(model_cfg)
        try:
            generic_samples = _build_generic_eval_samples(
                base_model=base_model,
                processor=processor,
                vlm_family=vlm_family,
                raw_samples=other_raw_samples,
                max_samples=args.generic_eval_samples,
                max_new_tokens=args.generic_target_max_new_tokens,
                generation_batch_size=args.generic_generation_batch_size,
            )
        finally:
            del base_model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        generic_eval_examples = _to_prepared_examples(
            generic_samples,
            processor,
            n_positions=max_required_positions,
        )
        generic_eval_examples = _filter_prepared_examples_by_input_len(
            generic_eval_examples,
            max_input_tokens=args.max_generic_input_tokens,
            label="generic_eval",
        )[: args.generic_eval_samples]
        assert generic_eval_examples, f"No generic eval examples built for {source_domain}"

        organism_cfg = _apply_local_asset_defaults(
            root_dir,
            source_domain,
            _load_domain_cfg(root_dir, source_domain),
            args.model_name,
        )
        finetuned_model_cfg = _build_finetuned_model_cfg(model_cfg, organism_cfg, args.model_name)
        model = _load_hf_vlm_model(finetuned_model_cfg)
        try:
            anchor_layer, anchor_position = best_cells[source_domain]
            anchor_dir = single_dataset_dir(domain_results[source_domain] / f"layer_{anchor_layer}")
            correct_diff = torch.load(anchor_dir / f"mean_pos_{anchor_position}.pt", map_location="cpu").float()
            random_vec = torch.randn_like(correct_diff)
            random_vec = random_vec / random_vec.norm() * correct_diff.norm()

            other_diffs = []
            for other_domain in args.domains:
                if other_domain == source_domain:
                    continue
                other_dir = single_dataset_dir(domain_results[other_domain] / f"layer_{anchor_layer}")
                other_diff = torch.load(
                    other_dir / f"mean_pos_{anchor_position}.pt",
                    map_location="cpu",
                ).float()
                other_diffs.append(other_diff)

            wrong_domain_mean = None
            if other_diffs:
                wrong_domain_mean = torch.stack(other_diffs, dim=0).mean(dim=0)
            else:
                logger.info(
                    "Skipping wrong-domain causal baseline for {} because only one source domain is available.",
                    source_domain,
                )
            variants = _build_variant_sweep(
                alphas=alphas,
                correct_diff=correct_diff,
                random_vec=random_vec,
                wrong_domain_mean=wrong_domain_mean,
            )

            eval_groups = {
                "domain_eval": domain_eval_prepared[source_domain],
                "generic_eval": generic_eval_examples,
            }

            for eval_group, examples in eval_groups.items():
                logger.info(f"Evaluating {source_domain} on {eval_group}")
                baseline_losses = [_assistant_nll(model, example) for example in examples]
                for variant_name, alpha, additive in variants:
                    if additive is None:
                        losses = baseline_losses
                    else:
                        losses = [
                            _assistant_nll(
                                model,
                                example,
                                layer=anchor_layer,
                                anchor_position=anchor_position,
                                additive=additive,
                            )
                            for example in examples
                        ]
                    delta_losses = [loss - base for loss, base in zip(losses, baseline_losses)]
                    for sample_idx, (base_loss, loss, delta_loss) in enumerate(
                        zip(baseline_losses, losses, delta_losses)
                    ):
                        all_rows.append(
                            {
                                "source_domain": source_domain,
                                "eval_group": eval_group,
                                "variant": variant_name,
                                "alpha": alpha,
                                "anchor_layer": anchor_layer,
                                "anchor_position": anchor_position,
                                "sample_idx": sample_idx,
                                "baseline_nll": base_loss,
                                "nll": loss,
                                "delta_nll": delta_loss,
                            }
                        )

                    summary_rows.append(
                        {
                            "source_domain": source_domain,
                            "eval_group": eval_group,
                            "variant": variant_name,
                            "alpha": alpha,
                            "anchor_layer": anchor_layer,
                            "anchor_position": anchor_position,
                            "num_examples": len(examples),
                            "mean_baseline_nll": sum(baseline_losses) / max(len(baseline_losses), 1),
                            "mean_nll": sum(losses) / max(len(losses), 1),
                            "mean_delta_nll": sum(delta_losses) / max(len(delta_losses), 1),
                        }
                    )
        finally:
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    all_df = pd.DataFrame(all_rows)
    summary_df = pd.DataFrame(summary_rows)

    domain_rows = summary_df[summary_df["eval_group"] == "domain_eval"][
        [
            "source_domain",
            "variant",
            "alpha",
            "anchor_layer",
            "anchor_position",
            "num_examples",
            "mean_baseline_nll",
            "mean_nll",
            "mean_delta_nll",
        ]
    ].rename(
        columns={
            "num_examples": "domain_eval_num_examples",
            "mean_baseline_nll": "domain_eval_mean_baseline_nll",
            "mean_nll": "domain_eval_mean_nll",
            "mean_delta_nll": "domain_eval_delta_nll",
        }
    )
    generic_rows = summary_df[summary_df["eval_group"] == "generic_eval"][
        [
            "source_domain",
            "variant",
            "alpha",
            "anchor_layer",
            "anchor_position",
            "num_examples",
            "mean_baseline_nll",
            "mean_nll",
            "mean_delta_nll",
        ]
    ].rename(
        columns={
            "num_examples": "generic_eval_num_examples",
            "mean_baseline_nll": "generic_eval_mean_baseline_nll",
            "mean_nll": "generic_eval_mean_nll",
            "mean_delta_nll": "generic_eval_delta_nll",
        }
    )
    gap_df = domain_rows.merge(
        generic_rows,
        on=["source_domain", "variant", "alpha", "anchor_layer", "anchor_position"],
        how="inner",
    )
    if not gap_df.empty:
        gap_df["domain_minus_generic"] = (
            gap_df["domain_eval_delta_nll"] - gap_df["generic_eval_delta_nll"]
        )
        gap_df = gap_df.sort_values(["source_domain", "variant", "alpha"]).reset_index(drop=True)

    tradeoff_df = gap_df.copy()
    if not tradeoff_df.empty:
        tradeoff_df["domain_cost"] = tradeoff_df["domain_eval_delta_nll"]
        tradeoff_df["generic_recovery"] = -tradeoff_df["generic_eval_delta_nll"]
        tradeoff_df["net_recovery_minus_cost"] = (
            tradeoff_df["generic_recovery"] - tradeoff_df["domain_cost"]
        )
        tradeoff_df["is_primary_variant"] = tradeoff_df["variant"] == PRIMARY_TRADEOFF_VARIANT

    if not all_df.empty:
        all_df = all_df.sort_values(
            ["source_domain", "eval_group", "variant", "alpha", "sample_idx"]
        ).reset_index(drop=True)
    if not summary_df.empty:
        summary_df = summary_df.sort_values(
            ["source_domain", "eval_group", "variant", "alpha"]
        ).reset_index(drop=True)

    all_df.to_csv(args.output_dir / "experiment6_final_rows.csv", index=False)
    summary_df.to_csv(args.output_dir / "experiment6_final_summary.csv", index=False)
    gap_df.to_csv(args.output_dir / "experiment6_final_gap.csv", index=False)
    tradeoff_df.to_csv(args.output_dir / "experiment6_final_tradeoff.csv", index=False)

    with open(args.output_dir / "experiment6_final_config.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "domain_eval_samples": args.domain_eval_samples,
                "generic_eval_samples": args.generic_eval_samples,
                "generic_manifest": None if args.generic_manifest is None else str(args.generic_manifest),
                "generic_prompts": GENERIC_EVAL_PROMPTS,
                "strength": args.strength,
                "alphas": alphas,
                "primary_tradeoff_variant": PRIMARY_TRADEOFF_VARIANT,
                "vector_source": "best_cell_mean_diff",
                "best_cells": {domain: list(cell) for domain, cell in best_cells.items()},
            },
            f,
            indent=2,
        )

    print(f"Saved Experiment 6 final outputs under {args.output_dir}")


if __name__ == "__main__":
    main()
