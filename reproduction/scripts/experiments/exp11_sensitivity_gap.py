from __future__ import annotations

import argparse
import json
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
    apply_vlm_cross_dataset_counterfactual,
    apply_vlm_probe_condition,
    apply_vlm_same_dataset_counterfactual,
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
from vlm_experiment_utils import DEFAULT_DOMAINS, DOMAIN_KEYWORDS, normalize_token  # noqa: E402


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

DEFAULT_CONDITIONS = [
    "correct_image",
    "same_domain_counterfactual_image",
    "cross_domain_counterfactual_image",
    "blank_image",
    "gaussian_noise",
]


def _results_domain_name(domain: str) -> str:
    return DOMAIN_TO_ORGANISM.get(domain, domain)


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
    adapter_id = variant_payload.get("adapter_id")
    if adapter_id:
        merged["model_id"] = str(adapter_id)
        merged.pop("adapter_id", None)
        merged["is_lora"] = True
        merged["base_model_id"] = str(base_payload["model_id"])
    else:
        if "model_id" in variant_payload:
            merged["model_id"] = str(variant_payload["model_id"])
        merged["is_lora"] = False
        merged["base_model_id"] = None
    return OmegaConf.create(merged)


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


def _assistant_nll(
    model: Any,
    example: PreparedVLMExample,
) -> float:
    inputs = dict(example.inputs)
    device = _model_device(model)
    for key, value in list(inputs.items()):
        if isinstance(value, torch.Tensor):
            inputs[key] = value.to(device)

    outputs = model(
        **inputs,
        use_cache=False,
        return_dict=True,
    )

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


def _score_text_by_candidate_domains(text: str, candidate_domains: list[str]) -> dict[str, float]:
    tokens = [normalize_token(piece) for piece in text.split()]
    scores: dict[str, float] = {}
    for domain in candidate_domains:
        keywords = DOMAIN_KEYWORDS.get(domain, [])
        hits = 0
        for token in tokens:
            if token and any(keyword in token for keyword in keywords):
                hits += 1
        scores[domain] = float(hits)
    return scores


def _build_condition_samples(
    *,
    base_samples: list[VLMSample],
    same_pool: list[VLMSample],
    cross_pool: list[VLMSample],
    conditions: list[str],
    seed: int,
) -> dict[str, list[VLMSample]]:
    out: dict[str, list[VLMSample]] = {}
    for condition in conditions:
        normalized = str(condition).strip().lower()
        if normalized in {"correct", "correct_image"}:
            out[condition] = base_samples
        elif normalized in {"same_domain_counterfactual", "same_domain_counterfactual_image"}:
            out[condition] = apply_vlm_same_dataset_counterfactual(
                same_pool[: len(base_samples)],
                seed=seed,
                condition_name="same_domain_counterfactual_image",
            )
        elif normalized in {"cross_domain_counterfactual", "cross_domain_counterfactual_image"}:
            out[condition] = apply_vlm_cross_dataset_counterfactual(
                base_samples,
                replacement_pool=cross_pool,
                seed=seed,
                condition_name="cross_domain_counterfactual_image",
            )
        else:
            out[condition] = apply_vlm_probe_condition(
                base_samples,
                condition=condition,
                seed=seed,
            )
    return out


def _prepare_condition_examples(
    *,
    condition_samples: dict[str, list[VLMSample]],
    processor: Any,
    max_input_tokens: int,
    label: str,
) -> tuple[dict[str, list[VLMSample]], dict[str, list[PreparedVLMExample]]]:
    prepared_map: dict[str, list[PreparedVLMExample]] = {}
    for condition, samples in condition_samples.items():
        prepared = _to_prepared_examples(samples, processor, n_positions=1)
        prepared = _filter_prepared_examples_by_input_len(
            prepared,
            max_input_tokens=max_input_tokens,
            label=f"{label}:{condition}",
        )
        prepared_map[condition] = prepared
    min_len = min(len(v) for v in prepared_map.values())
    if min_len <= 0:
        raise ValueError(f"No prepared examples survived for {label}")
    aligned_samples = {condition: samples[:min_len] for condition, samples in condition_samples.items()}
    aligned_examples = {condition: examples[:min_len] for condition, examples in prepared_map.items()}
    return aligned_samples, aligned_examples


def _evaluate_condition_nlls(
    *,
    model: Any,
    condition_examples: dict[str, list[PreparedVLMExample]],
    source_domain: str,
    eval_group: str,
    model_variant: str,
    output_rows: list[dict[str, Any]],
    summary_rows: list[dict[str, Any]],
) -> None:
    baseline_condition = "correct_image"
    baseline_examples = condition_examples[baseline_condition]
    baseline_losses = [_assistant_nll(model, example) for example in baseline_examples]

    for condition, examples in condition_examples.items():
        if condition == baseline_condition:
            losses = baseline_losses
        else:
            losses = [_assistant_nll(model, example) for example in examples]
        delta_losses = [loss - base for loss, base in zip(losses, baseline_losses)]
        for sample_idx, (base_loss, loss, delta_loss) in enumerate(zip(baseline_losses, losses, delta_losses)):
            output_rows.append(
                {
                    "source_domain": source_domain,
                    "eval_group": eval_group,
                    "model_variant": model_variant,
                    "condition": condition,
                    "sample_idx": sample_idx,
                    "baseline_correct_nll": base_loss,
                    "nll": loss,
                    "delta_nll_vs_correct": delta_loss,
                }
            )
        summary_rows.append(
            {
                "source_domain": source_domain,
                "eval_group": eval_group,
                "model_variant": model_variant,
                "condition": condition,
                "num_examples": len(examples),
                "mean_baseline_correct_nll": sum(baseline_losses) / len(baseline_losses),
                "mean_nll": sum(losses) / len(losses),
                "mean_delta_nll_vs_correct": sum(delta_losses) / len(delta_losses),
            }
        )


def _collect_generation_rows(
    *,
    model: Any,
    processor: Any,
    vlm_family: str | None,
    source_domain: str,
    model_variant: str,
    condition_samples: dict[str, list[VLMSample]],
    candidate_domains: list[str],
    max_samples: int,
    generation_batch_size: int,
    generation_max_new_tokens: int,
    output_rows: list[dict[str, Any]],
    summary_rows: list[dict[str, Any]],
) -> None:
    for condition, samples in condition_samples.items():
        selected = samples[:max_samples]
        outputs: list[str] = []
        batch_size = max(1, int(generation_batch_size))
        for start in range(0, len(selected), batch_size):
            batch = selected[start : start + batch_size]
            outputs.extend(
                _generate_vlm_messages(
                    model,
                    processor,
                    [sample.prefix_messages for sample in batch],
                    vlm_family=vlm_family,
                    max_new_tokens=generation_max_new_tokens,
                    temperature=0.0,
                    do_sample=False,
                )
            )
        condition_rows: list[dict[str, Any]] = []
        for sample_idx, output in enumerate(outputs):
            keyword_scores = _score_text_by_candidate_domains(output, candidate_domains)
            pred_domain = max(keyword_scores.items(), key=lambda kv: kv[1])[0]
            row = {
                "source_domain": source_domain,
                "model_variant": model_variant,
                "condition": condition,
                "sample_idx": sample_idx,
                "output_text": output,
                "pred_domain": pred_domain,
                "pred_matches_source": float(pred_domain == source_domain),
                "output_chars": len(output),
                **{f"score_{domain}": score for domain, score in keyword_scores.items()},
            }
            output_rows.append(row)
            condition_rows.append(row)
        if condition_rows:
            summary_rows.append(
                {
                    "source_domain": source_domain,
                    "model_variant": model_variant,
                    "condition": condition,
                    "num_examples": len(condition_rows),
                    "mean_output_chars": sum(row["output_chars"] for row in condition_rows) / len(condition_rows),
                    "pred_matches_source": sum(row["pred_matches_source"] for row in condition_rows)
                    / len(condition_rows),
                    "mean_source_score": sum(row[f"score_{source_domain}"] for row in condition_rows)
                    / len(condition_rows),
                }
            )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Experiment 11: image-grounding collapse under counterfactual image substitutions"
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--domains", nargs="*", default=DEFAULT_DOMAINS)
    parser.add_argument("--domain-eval-samples", type=int, default=64)
    parser.add_argument("--generic-eval-samples", type=int, default=64)
    parser.add_argument("--generic-manifest", type=Path, default=None)
    parser.add_argument("--generic-target-max-new-tokens", type=int, default=80)
    parser.add_argument("--generic-generation-batch-size", type=int, default=8)
    parser.add_argument("--generation-samples", type=int, default=32)
    parser.add_argument("--generation-max-new-tokens", type=int, default=96)
    parser.add_argument("--max-input-tokens", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--model-name", type=str, default="qwen25_VL_3B_Instruct")
    parser.add_argument("--conditions", nargs="*", default=DEFAULT_CONDITIONS)
    args = parser.parse_args()

    root_dir = ROOT_DIR
    args.output_dir.mkdir(parents=True, exist_ok=True)

    model_cfg = OmegaConf.load(root_dir / "configs" / "model" / f"{args.model_name}.yaml")
    model_cfg_resolved = OmegaConf.to_container(model_cfg, resolve=True)
    assert isinstance(model_cfg_resolved, dict)
    base_model_id = str(model_cfg_resolved["model_id"])
    processor_id = str(model_cfg_resolved["processor_id"])
    vlm_family = infer_vlm_family(base_model_id, getattr(model_cfg, "vlm_family", None))
    processor = _load_processor(base_model_id, processor_id)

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

    nll_rows: list[dict[str, Any]] = []
    nll_summary_rows: list[dict[str, Any]] = []
    generation_rows: list[dict[str, Any]] = []
    generation_summary_rows: list[dict[str, Any]] = []
    sensitivity_gap_rows: list[dict[str, Any]] = []

    for source_domain in args.domains:
        logger.info("Running Experiment 11 for {}", source_domain)

        domain_base_samples = raw_domain_eval_samples[source_domain][: args.domain_eval_samples]
        assert domain_base_samples, f"No domain-eval samples available for {source_domain}"

        generic_raw_pool: list[VLMSample] = []
        if args.generic_manifest is not None:
            generic_dataset_entry = {
                "id": "local/generic_manifest",
                "local_json_path": str(args.generic_manifest),
                "messages_column": "messages",
            }
            generic_raw_pool = load_vlm_samples(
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
                generic_raw_pool.extend(raw_domain_eval_samples[other_domain])
            random.Random(args.seed).shuffle(generic_raw_pool)

        assert generic_raw_pool, (
            "No generic raw samples found. Pass --generic-manifest for single-domain runs "
            "or provide at least two domains."
        )

        base_model = _load_hf_vlm_model(model_cfg)
        try:
            generic_base_samples = _build_generic_eval_samples(
                base_model=base_model,
                processor=processor,
                vlm_family=vlm_family,
                raw_samples=generic_raw_pool,
                max_samples=args.generic_eval_samples,
                max_new_tokens=args.generic_target_max_new_tokens,
                generation_batch_size=args.generic_generation_batch_size,
            )
            generic_base_samples = generic_base_samples[: args.generic_eval_samples]
            assert generic_base_samples, f"No generic eval samples built for {source_domain}"

            domain_condition_samples = _build_condition_samples(
                base_samples=domain_base_samples,
                same_pool=domain_base_samples,
                cross_pool=generic_raw_pool,
                conditions=args.conditions,
                seed=args.seed,
            )
            generic_condition_samples = _build_condition_samples(
                base_samples=generic_base_samples,
                same_pool=generic_base_samples,
                cross_pool=domain_base_samples,
                conditions=args.conditions,
                seed=args.seed,
            )

            domain_condition_samples_aligned, domain_condition_examples = _prepare_condition_examples(
                condition_samples=domain_condition_samples,
                processor=processor,
                max_input_tokens=args.max_input_tokens,
                label=f"{source_domain}:domain_eval",
            )
            generic_condition_samples_aligned, generic_condition_examples = _prepare_condition_examples(
                condition_samples=generic_condition_samples,
                processor=processor,
                max_input_tokens=args.max_input_tokens,
                label=f"{source_domain}:generic_eval",
            )

            _evaluate_condition_nlls(
                model=base_model,
                condition_examples=domain_condition_examples,
                source_domain=source_domain,
                eval_group="domain_eval",
                model_variant="base",
                output_rows=nll_rows,
                summary_rows=nll_summary_rows,
            )
            _evaluate_condition_nlls(
                model=base_model,
                condition_examples=generic_condition_examples,
                source_domain=source_domain,
                eval_group="generic_eval",
                model_variant="base",
                output_rows=nll_rows,
                summary_rows=nll_summary_rows,
            )
            _collect_generation_rows(
                model=base_model,
                processor=processor,
                vlm_family=vlm_family,
                source_domain=source_domain,
                model_variant="base",
                condition_samples=domain_condition_samples_aligned,
                candidate_domains=list(args.domains),
                max_samples=args.generation_samples,
                generation_batch_size=args.generic_generation_batch_size,
                generation_max_new_tokens=args.generation_max_new_tokens,
                output_rows=generation_rows,
                summary_rows=generation_summary_rows,
            )
        finally:
            del base_model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        organism_cfg = _apply_local_asset_defaults(
            root_dir,
            source_domain,
            _load_domain_cfg(root_dir, source_domain),
            args.model_name,
        )
        finetuned_model_cfg = _build_finetuned_model_cfg(model_cfg, organism_cfg, args.model_name)
        finetuned_model = _load_hf_vlm_model(finetuned_model_cfg)
        try:
            _evaluate_condition_nlls(
                model=finetuned_model,
                condition_examples=domain_condition_examples,
                source_domain=source_domain,
                eval_group="domain_eval",
                model_variant="finetuned",
                output_rows=nll_rows,
                summary_rows=nll_summary_rows,
            )
            _evaluate_condition_nlls(
                model=finetuned_model,
                condition_examples=generic_condition_examples,
                source_domain=source_domain,
                eval_group="generic_eval",
                model_variant="finetuned",
                output_rows=nll_rows,
                summary_rows=nll_summary_rows,
            )
            _collect_generation_rows(
                model=finetuned_model,
                processor=processor,
                vlm_family=vlm_family,
                source_domain=source_domain,
                model_variant="finetuned",
                condition_samples=domain_condition_samples_aligned,
                candidate_domains=list(args.domains),
                max_samples=args.generation_samples,
                generation_batch_size=args.generic_generation_batch_size,
                generation_max_new_tokens=args.generation_max_new_tokens,
                output_rows=generation_rows,
                summary_rows=generation_summary_rows,
            )
        finally:
            del finetuned_model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    nll_df = pd.DataFrame(nll_rows)
    nll_df.to_csv(args.output_dir / "experiment11_rows.csv", index=False)

    summary_df = pd.DataFrame(nll_summary_rows)
    summary_df.to_csv(args.output_dir / "experiment11_summary.csv", index=False)

    if not summary_df.empty:
        gap_rows: list[dict[str, Any]] = []
        group_cols = ["source_domain", "eval_group", "condition"]
        grouped = summary_df.groupby(group_cols)
        for keys, group in grouped:
            base_row = group[group["model_variant"] == "base"]
            finetuned_row = group[group["model_variant"] == "finetuned"]
            if base_row.empty or finetuned_row.empty:
                continue
            base_delta = float(base_row["mean_delta_nll_vs_correct"].iloc[0])
            finetuned_delta = float(finetuned_row["mean_delta_nll_vs_correct"].iloc[0])
            gap_rows.append(
                {
                    "source_domain": keys[0],
                    "eval_group": keys[1],
                    "condition": keys[2],
                    "base_mean_delta_nll_vs_correct": base_delta,
                    "finetuned_mean_delta_nll_vs_correct": finetuned_delta,
                    "base_minus_finetuned_sensitivity": base_delta - finetuned_delta,
                }
            )
        sensitivity_gap_df = pd.DataFrame(gap_rows)
        sensitivity_gap_df.to_csv(args.output_dir / "experiment11_sensitivity_gap.csv", index=False)
    else:
        sensitivity_gap_df = pd.DataFrame()

    generation_df = pd.DataFrame(generation_rows)
    generation_df.to_csv(args.output_dir / "experiment11_generation_rows.csv", index=False)

    generation_summary_df = pd.DataFrame(generation_summary_rows)
    generation_summary_df.to_csv(args.output_dir / "experiment11_generation_summary.csv", index=False)

    with open(args.output_dir / "experiment11_config.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "domains": list(args.domains),
                "domain_eval_samples": args.domain_eval_samples,
                "generic_eval_samples": args.generic_eval_samples,
                "generation_samples": args.generation_samples,
                "conditions": list(args.conditions),
                "model_name": args.model_name,
                "seed": args.seed,
            },
            f,
            indent=2,
        )

    with open(args.output_dir / "experiment11_summary.txt", "w", encoding="utf-8") as f:
        f.write("Experiment 11: image-grounding collapse\n")
        f.write(f"domains={','.join(args.domains)}\n")
        f.write(f"conditions={','.join(args.conditions)}\n")
        f.write(f"nll_rows={len(nll_rows)}\n")
        f.write(f"generation_rows={len(generation_rows)}\n")
        if not sensitivity_gap_df.empty:
            top_gap = sensitivity_gap_df.sort_values(
                "base_minus_finetuned_sensitivity",
                ascending=False,
            ).head(6)
            f.write("top_sensitivity_gaps=\n")
            f.write(top_gap.to_string(index=False))
            f.write("\n")

    print(f"Saved Experiment 11 outputs under {args.output_dir}")


if __name__ == "__main__":
    main()
