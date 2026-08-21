"""
Cross-family Exp11 NLL sensitivity probe (focused, minimal).

Why this script exists:
  scripts/run_vlm_experiment11_image_grounding.py works for Qwen2.5-VL-3B-Instruct
  but trips on per-family bugs in the BATCHED generation paths for Mllama
  (Llama-3.2-V-11B) and LLaVA-NeXT-Llama3-8B. This probe sidesteps those paths
  entirely by:
    (a) reusing only the PROVEN single-sample `prepare_vlm_example` helper
        (the same one Exp10A uses across all 4 families), and
    (b) computing NLL of the EXISTING assistant text already present in the
        organism + generic manifests -- no generation step at all.

What it produces per (family, domain, seed) cell:
  probe_summary.csv : one row per (eval_group, model_variant, condition)
    with mean_nll, mean_delta_nll_vs_correct, num_examples
  probe_rows.csv    : one row per sample x condition x variant with raw NLL
  probe_sensitivity_gap.csv : per (eval_group, condition), base_minus_ft sensitivity
  probe_config.json : exact CLI / paths / model ids
  probe_summary.txt : human-readable header

Conditions (mirrors paper Exp11 vocabulary):
  correct_image, blank_image, gaussian_noise,
  same_domain_counterfactual_image, cross_domain_counterfactual_image

Qwen2-VL-2B is intentionally NOT a supported family here: its released
AdaptLLM checkpoint has a vision_merger shape mismatch that we cannot
patch without random reinit;
"""
from __future__ import annotations

import argparse
import gc
import json
import random
import sys
import time
import traceback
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
    PreparedVLMExample,
    VLMSample,
    apply_vlm_cross_dataset_counterfactual,
    apply_vlm_probe_condition,
    apply_vlm_same_dataset_counterfactual,
    build_single_processor_vision_kwargs,
    infer_vlm_family,
    load_vlm_samples,
    normalize_processor_prompt_text,
    prepare_vlm_example,
)
from diffing.methods.vlm_activation_difference_lens.method import (  # noqa: E402
    _load_hf_vlm_model,
    _load_processor,
    _model_device,
)
from diffing.methods.vlm_activation_difference_lens.util import (  # noqa: E402
    resolve_local_hf_snapshot_path,
)


SUPPORTED_FAMILIES = {"llama32_11B_Vision_Instruct", "llava_next_llama3_8B"}

DEFAULT_DOMAINS = ["adaptllm_biomed", "adaptllm_food", "adaptllm_remote_sensing"]

DEFAULT_CONDITIONS = [
    "correct_image",
    "blank_image",
    "gaussian_noise",
    "same_domain_counterfactual_image",
    "cross_domain_counterfactual_image",
]


# --------------------------------------------------------------------------- #
# Config / model_cfg helpers
# --------------------------------------------------------------------------- #


def _load_model_yaml(family: str) -> Any:
    return OmegaConf.load(ROOT_DIR / "configs" / "model" / f"{family}.yaml")


def _load_organism_yaml(domain: str) -> Any:
    return OmegaConf.load(ROOT_DIR / "configs" / "organism" / f"{domain}.yaml")


def _build_finetuned_model_cfg(base_model_cfg: Any, organism_cfg: Any, family: str) -> Any:
    """Merge organism FT model id into the base model_cfg block."""
    base_payload = OmegaConf.to_container(base_model_cfg, resolve=True)
    ft_payload = OmegaConf.to_container(
        organism_cfg["finetuned_models"][family]["default"],
        resolve=True,
    )
    assert isinstance(base_payload, dict) and isinstance(ft_payload, dict)
    merged = dict(base_payload)
    merged.update(ft_payload)
    adapter_id = ft_payload.get("adapter_id")
    if adapter_id:
        merged["model_id"] = str(adapter_id)
        merged.pop("adapter_id", None)
        merged["is_lora"] = True
        merged["base_model_id"] = str(base_payload["model_id"])
    else:
        if "model_id" in ft_payload:
            merged["model_id"] = str(ft_payload["model_id"])
        merged["is_lora"] = False
        # Keep base_model_id so the vision_config merge in _load_hf_vlm_model can find it.
        merged["base_model_id"] = str(base_payload["model_id"])
    # Try to resolve a local snapshot path so HF_HUB_OFFLINE works.
    resolved = resolve_local_hf_snapshot_path(str(merged["model_id"]))
    if resolved:
        merged["model_id"] = resolved
    return OmegaConf.create(merged)


# --------------------------------------------------------------------------- #
# Sample loading
# --------------------------------------------------------------------------- #


def _load_domain_samples(domain: str, *, max_samples: int, seed: int) -> list[VLMSample]:
    organism_cfg = _load_organism_yaml(domain)
    dataset_entry = OmegaConf.to_container(organism_cfg["dataset"], resolve=True)
    assert isinstance(dataset_entry, dict)
    samples = load_vlm_samples(
        dict(dataset_entry),
        split="train",
        max_samples=max_samples,
        seed=seed,
        messages_column=str(dataset_entry.get("messages_column", "messages")),
    )
    return samples


def _load_generic_samples(manifest_path: Path, *, max_samples: int, seed: int) -> list[VLMSample]:
    dataset_entry = {
        "id": "local/generic_manifest",
        "local_json_path": str(manifest_path),
        "messages_column": "messages",
    }
    return load_vlm_samples(
        dataset_entry,
        split="train",
        max_samples=max_samples,
        seed=seed,
        messages_column="messages",
    )


# --------------------------------------------------------------------------- #
# Probe condition expansion
# --------------------------------------------------------------------------- #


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
        norm = condition.strip().lower()
        if norm in {"correct", "correct_image"}:
            out[condition] = base_samples
        elif norm in {"same_domain_counterfactual_image", "same_domain_counterfactual"}:
            pool = same_pool[: len(base_samples)]
            out[condition] = apply_vlm_same_dataset_counterfactual(
                pool, seed=seed, condition_name="same_domain_counterfactual_image"
            )
        elif norm in {"cross_domain_counterfactual_image", "cross_domain_counterfactual"}:
            out[condition] = apply_vlm_cross_dataset_counterfactual(
                base_samples,
                replacement_pool=cross_pool,
                seed=seed,
                condition_name="cross_domain_counterfactual_image",
            )
        else:
            out[condition] = apply_vlm_probe_condition(
                base_samples, condition=condition, seed=seed
            )
    return out


# --------------------------------------------------------------------------- #
# Preparation + NLL evaluation
# --------------------------------------------------------------------------- #


def _prepare_example_fallback(
    sample: VLMSample,
    *,
    processor: Any,
    vlm_family: str,
    device: torch.device,
) -> PreparedVLMExample | None:
    """Robust fallback when `prepare_vlm_example` returns None.

    Strategy: tokenize the assistant text alone (no special tokens), then take
    the LAST `len(answer_ids)` positions of the full_ids as the answer region.
    This avoids any prefix/full tokenization mismatch at the chat-template
    assistant-boundary that affects some LLaVA-Next and Mllama variants.
    """
    full_text = processor.apply_chat_template(
        sample.full_messages, tokenize=False, add_generation_prompt=False
    )
    full_text = normalize_processor_prompt_text(full_text, processor=processor, vlm_family=vlm_family)
    full_vision_kwargs = build_single_processor_vision_kwargs(
        sample.full_messages, vlm_family=vlm_family
    )
    full_inputs = processor(
        text=[full_text], padding=False, return_tensors="pt", **full_vision_kwargs
    )
    full_ids = full_inputs["input_ids"][0].detach().cpu()

    # Tokenize the assistant text alone WITHOUT special tokens / chat template.
    tokenizer = processor.tokenizer
    answer_ids = tokenizer(
        sample.assistant_text, add_special_tokens=False, return_tensors="pt"
    )["input_ids"][0].detach().cpu()
    n_answer = int(answer_ids.numel())
    n_full = int(full_ids.numel())
    if n_answer <= 0 or n_full <= n_answer + 1:
        return None
    # The answer must lie within the last ~16 tokens of full_ids (allowing for
    # post-answer EOT / EOS markers in the chat template).
    candidate_end = n_full
    for end in range(n_full, max(n_full - 16, n_answer), -1):
        if torch.equal(full_ids[end - n_answer : end], answer_ids):
            candidate_end = end
            break
    prefix_len = candidate_end - n_answer
    if prefix_len <= 0 or prefix_len >= n_full:
        # Fall back: just take the last n_answer tokens (relaxed, since chat
        # template may insert different sub-tokenizations near the boundary).
        prefix_len = max(n_full - n_answer, 1)

    inputs_moved: dict[str, Any] = {}
    for key, value in full_inputs.items():
        inputs_moved[key] = value.to(device) if isinstance(value, torch.Tensor) else value
    positions = [prefix_len]  # n_positions=1 for compatibility with downstream
    assistant_token_ids = [int(full_ids[prefix_len].item())]
    return PreparedVLMExample(
        inputs=inputs_moved,
        input_ids=full_ids,
        assistant_positions=positions,
        assistant_token_ids=assistant_token_ids,
        prefix_len=int(prefix_len),
    )


def _prepare_examples(
    samples: list[VLMSample],
    processor: Any,
    *,
    vlm_family: str,
    max_input_tokens: int,
    label: str,
) -> list[PreparedVLMExample | None]:
    prepared: list[PreparedVLMExample | None] = []
    fallback_used = 0
    for sample in samples:
        try:
            example = prepare_vlm_example(
                sample,
                processor=processor,
                n_positions=1,
                device=torch.device("cpu"),
                vlm_family=vlm_family,
            )
        except Exception as e:  # noqa: BLE001
            logger.warning("[{}] prepare failed for sample: {}", label, e)
            example = None
        if example is None:
            # Try robust fallback.
            try:
                example = _prepare_example_fallback(
                    sample,
                    processor=processor,
                    vlm_family=vlm_family,
                    device=torch.device("cpu"),
                )
                if example is not None:
                    fallback_used += 1
            except Exception as e:  # noqa: BLE001
                logger.warning("[{}] fallback prepare failed: {}", label, e)
                example = None
        if example is not None and max_input_tokens > 0:
            if int(example.input_ids.shape[0]) > max_input_tokens:
                example = None
        prepared.append(example)
    kept = sum(e is not None for e in prepared)
    logger.info("[prepare/{}] kept {}/{} (fallback={})", label, kept, len(prepared), fallback_used)
    return prepared


def _align_conditions(
    prepared_per_condition: dict[str, list[PreparedVLMExample | None]],
) -> list[int]:
    """Return the indices for which EVERY condition yielded a valid example."""
    if not prepared_per_condition:
        return []
    n = len(next(iter(prepared_per_condition.values())))
    keep: list[int] = []
    for i in range(n):
        if all(prepared_per_condition[cond][i] is not None for cond in prepared_per_condition):
            keep.append(i)
    return keep


@torch.no_grad()
def _assistant_nll(model: Any, example: PreparedVLMExample) -> float:
    """NLL of the answer tokens (positions >= prefix_len) under the model."""
    inputs = dict(example.inputs)
    device = _model_device(model)
    for key, value in list(inputs.items()):
        if isinstance(value, torch.Tensor):
            inputs[key] = value.to(device)

    outputs = model(**inputs, use_cache=False, return_dict=True)
    start = int(example.prefix_len)
    input_ids = inputs["input_ids"]
    logits = outputs.logits.float()
    pred_logits = logits[:, start - 1 : -1, :]
    labels = input_ids[:, start:]
    if pred_logits.shape[1] != labels.shape[1]:
        m = min(int(pred_logits.shape[1]), int(labels.shape[1]))
        pred_logits = pred_logits[:, :m, :]
        labels = labels[:, :m]
    loss = F.cross_entropy(
        pred_logits.reshape(-1, pred_logits.shape[-1]),
        labels.reshape(-1),
        reduction="mean",
    )
    loss_value = float(loss.item())
    del loss, pred_logits, labels, logits, outputs, input_ids, inputs
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return loss_value


def _evaluate_model(
    *,
    model: Any,
    prepared_per_condition: dict[str, list[PreparedVLMExample]],
    keep_indices: list[int],
    source_domain: str,
    eval_group: str,
    model_variant: str,
    rows_out: list[dict[str, Any]],
    summary_out: list[dict[str, Any]],
) -> None:
    baseline = "correct_image"
    assert baseline in prepared_per_condition, "correct_image must be present"
    baseline_examples = [prepared_per_condition[baseline][i] for i in keep_indices]
    baseline_nlls: list[float] = []
    for ex in baseline_examples:
        baseline_nlls.append(_assistant_nll(model, ex))

    for condition in prepared_per_condition:
        examples = [prepared_per_condition[condition][i] for i in keep_indices]
        if condition == baseline:
            nlls = baseline_nlls
        else:
            nlls = [_assistant_nll(model, ex) for ex in examples]
        deltas = [n - b for n, b in zip(nlls, baseline_nlls)]
        for k, (b, n, d) in enumerate(zip(baseline_nlls, nlls, deltas)):
            rows_out.append(
                dict(
                    source_domain=source_domain,
                    eval_group=eval_group,
                    model_variant=model_variant,
                    condition=condition,
                    sample_idx=int(keep_indices[k]),
                    baseline_correct_nll=b,
                    nll=n,
                    delta_nll_vs_correct=d,
                )
            )
        summary_out.append(
            dict(
                source_domain=source_domain,
                eval_group=eval_group,
                model_variant=model_variant,
                condition=condition,
                num_examples=len(examples),
                mean_baseline_correct_nll=float(sum(baseline_nlls) / max(len(baseline_nlls), 1)),
                mean_nll=float(sum(nlls) / max(len(nlls), 1)),
                mean_delta_nll_vs_correct=float(sum(deltas) / max(len(deltas), 1)),
            )
        )


def _free_model(model: Any) -> None:
    try:
        del model
    except Exception:
        pass
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# --------------------------------------------------------------------------- #
# Main driver
# --------------------------------------------------------------------------- #


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", type=str, required=True, choices=sorted(SUPPORTED_FAMILIES))
    parser.add_argument("--domain", type=str, required=True, choices=DEFAULT_DOMAINS)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--generic-manifest", type=Path, required=True)
    parser.add_argument("--domain-eval-samples", type=int, default=64)
    parser.add_argument("--generic-eval-samples", type=int, default=64)
    parser.add_argument("--max-input-tokens", type=int, default=2048)
    parser.add_argument("--conditions", nargs="*", default=DEFAULT_CONDITIONS)
    parser.add_argument(
        "--skip-generic",
        action="store_true",
        help="Smoke-mode flag: only evaluate the domain_eval group.",
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.output_dir / "probe.log"
    logger.add(log_path, level="INFO")

    t0 = time.time()
    logger.info(
        "Cross-family NLL probe: family={} domain={} seed={} out={}",
        args.family,
        args.domain,
        args.seed,
        args.output_dir,
    )

    # Set Python / numpy / torch seeds for determinism in condition construction.
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    # ---- 1. Load model configs ----
    base_model_cfg = _load_model_yaml(args.family)
    base_model_id = str(OmegaConf.to_container(base_model_cfg, resolve=True)["model_id"])
    processor_id = str(OmegaConf.to_container(base_model_cfg, resolve=True)["processor_id"])
    vlm_family = infer_vlm_family(base_model_id, getattr(base_model_cfg, "vlm_family", None))
    logger.info("base_model_id={}, vlm_family={}", base_model_id, vlm_family)

    organism_cfg = _load_organism_yaml(args.domain)
    ft_model_cfg = _build_finetuned_model_cfg(base_model_cfg, organism_cfg, args.family)
    ft_model_id = str(OmegaConf.to_container(ft_model_cfg, resolve=True)["model_id"])
    logger.info("ft_model_id={}", ft_model_id)

    # ---- 2. Load processor (shared between base & FT; same tokenizer) ----
    processor = _load_processor(base_model_id, processor_id, model_cfg=base_model_cfg)

    # ---- 3. Load raw samples ----
    domain_pool_size = max(args.domain_eval_samples * 4, args.domain_eval_samples)
    raw_domain = _load_domain_samples(args.domain, max_samples=domain_pool_size, seed=args.seed)
    raw_domain_base = raw_domain[: args.domain_eval_samples]

    if not args.skip_generic:
        generic_pool_size = max(args.generic_eval_samples * 4, args.generic_eval_samples)
        raw_generic = _load_generic_samples(
            args.generic_manifest, max_samples=generic_pool_size, seed=args.seed
        )
        raw_generic_base = raw_generic[: args.generic_eval_samples]
    else:
        raw_generic = []
        raw_generic_base = []

    # ---- 4. Build condition variants ----
    domain_condition_samples = _build_condition_samples(
        base_samples=raw_domain_base,
        same_pool=raw_domain_base,
        cross_pool=raw_generic if raw_generic else raw_domain,  # fallback if generic skipped
        conditions=args.conditions,
        seed=args.seed,
    )
    if not args.skip_generic:
        generic_condition_samples = _build_condition_samples(
            base_samples=raw_generic_base,
            same_pool=raw_generic_base,
            cross_pool=raw_domain_base,
            conditions=args.conditions,
            seed=args.seed,
        )
    else:
        generic_condition_samples = {}

    # ---- 5. Prepare examples ----
    domain_prepared_full = {
        cond: _prepare_examples(
            samples,
            processor,
            vlm_family=vlm_family,
            max_input_tokens=args.max_input_tokens,
            label=f"domain:{cond}",
        )
        for cond, samples in domain_condition_samples.items()
    }
    domain_keep = _align_conditions(domain_prepared_full)
    domain_prepared = {
        cond: [domain_prepared_full[cond][i] for i in domain_keep]
        if domain_keep
        else []
        for cond in domain_prepared_full
    }
    domain_prepared_paired: dict[str, list[PreparedVLMExample]] = {
        cond: [ex for ex in lst if ex is not None] for cond, lst in domain_prepared.items()
    }
    logger.info("domain_eval kept {} aligned examples across all conditions", len(domain_keep))

    if not args.skip_generic:
        generic_prepared_full = {
            cond: _prepare_examples(
                samples,
                processor,
                vlm_family=vlm_family,
                max_input_tokens=args.max_input_tokens,
                label=f"generic:{cond}",
            )
            for cond, samples in generic_condition_samples.items()
        }
        generic_keep = _align_conditions(generic_prepared_full)
        generic_prepared = {
            cond: [generic_prepared_full[cond][i] for i in generic_keep]
            if generic_keep
            else []
            for cond in generic_prepared_full
        }
        generic_prepared_paired: dict[str, list[PreparedVLMExample]] = {
            cond: [ex for ex in lst if ex is not None] for cond, lst in generic_prepared.items()
        }
        logger.info("generic_eval kept {} aligned examples across all conditions", len(generic_keep))
    else:
        generic_keep = []
        generic_prepared_paired = {}

    assert domain_keep, "No domain_eval examples survived preparation."
    if not args.skip_generic:
        assert generic_keep, "No generic_eval examples survived preparation."

    rows: list[dict[str, Any]] = []
    summary: list[dict[str, Any]] = []

    # ---- 6. Evaluate base model ----
    logger.info("Loading BASE model: {}", base_model_id)
    t_base_load = time.time()
    base_model = _load_hf_vlm_model(base_model_cfg)
    logger.info("BASE loaded in {:.1f}s", time.time() - t_base_load)
    try:
        _evaluate_model(
            model=base_model,
            prepared_per_condition=domain_prepared_paired,
            keep_indices=list(range(len(domain_keep))),
            source_domain=args.domain,
            eval_group="domain_eval",
            model_variant="base",
            rows_out=rows,
            summary_out=summary,
        )
        if not args.skip_generic:
            _evaluate_model(
                model=base_model,
                prepared_per_condition=generic_prepared_paired,
                keep_indices=list(range(len(generic_keep))),
                source_domain=args.domain,
                eval_group="generic_eval",
                model_variant="base",
                rows_out=rows,
                summary_out=summary,
            )
    finally:
        _free_model(base_model)
        base_model = None

    # ---- 7. Evaluate FT model ----
    logger.info("Loading FT model: {}", ft_model_id)
    t_ft_load = time.time()
    ft_model = _load_hf_vlm_model(ft_model_cfg)
    logger.info("FT loaded in {:.1f}s", time.time() - t_ft_load)
    try:
        _evaluate_model(
            model=ft_model,
            prepared_per_condition=domain_prepared_paired,
            keep_indices=list(range(len(domain_keep))),
            source_domain=args.domain,
            eval_group="domain_eval",
            model_variant="finetuned",
            rows_out=rows,
            summary_out=summary,
        )
        if not args.skip_generic:
            _evaluate_model(
                model=ft_model,
                prepared_per_condition=generic_prepared_paired,
                keep_indices=list(range(len(generic_keep))),
                source_domain=args.domain,
                eval_group="generic_eval",
                model_variant="finetuned",
                rows_out=rows,
                summary_out=summary,
            )
    finally:
        _free_model(ft_model)
        ft_model = None

    # ---- 8. Write CSVs ----
    rows_df = pd.DataFrame(rows)
    summary_df = pd.DataFrame(summary)
    rows_df.to_csv(args.output_dir / "probe_rows.csv", index=False)
    summary_df.to_csv(args.output_dir / "probe_summary.csv", index=False)

    if not summary_df.empty:
        gap_rows: list[dict[str, Any]] = []
        for (sd, eg, cond), grp in summary_df.groupby(
            ["source_domain", "eval_group", "condition"]
        ):
            b = grp[grp["model_variant"] == "base"]
            f = grp[grp["model_variant"] == "finetuned"]
            if b.empty or f.empty:
                continue
            bd = float(b["mean_delta_nll_vs_correct"].iloc[0])
            fd = float(f["mean_delta_nll_vs_correct"].iloc[0])
            gap_rows.append(
                dict(
                    source_domain=sd,
                    eval_group=eg,
                    condition=cond,
                    base_mean_delta_nll_vs_correct=bd,
                    finetuned_mean_delta_nll_vs_correct=fd,
                    base_minus_finetuned_sensitivity=bd - fd,
                )
            )
        pd.DataFrame(gap_rows).to_csv(args.output_dir / "probe_sensitivity_gap.csv", index=False)

    cfg_blob = {
        "family": args.family,
        "vlm_family": vlm_family,
        "domain": args.domain,
        "seed": args.seed,
        "base_model_id": base_model_id,
        "ft_model_id": ft_model_id,
        "domain_eval_samples_requested": args.domain_eval_samples,
        "domain_eval_samples_kept": len(domain_keep),
        "generic_eval_samples_requested": (
            0 if args.skip_generic else args.generic_eval_samples
        ),
        "generic_eval_samples_kept": len(generic_keep),
        "conditions": list(args.conditions),
        "max_input_tokens": args.max_input_tokens,
        "wall_seconds": time.time() - t0,
    }
    with open(args.output_dir / "probe_config.json", "w", encoding="utf-8") as f:
        json.dump(cfg_blob, f, indent=2)

    with open(args.output_dir / "probe_summary.txt", "w", encoding="utf-8") as f:
        f.write("Cross-family Exp11 NLL probe\n")
        f.write(f"family={args.family} domain={args.domain} seed={args.seed}\n")
        f.write(f"base_model_id={base_model_id}\n")
        f.write(f"ft_model_id={ft_model_id}\n")
        f.write(f"domain_eval_kept={len(domain_keep)} generic_eval_kept={len(generic_keep)}\n")
        f.write(f"wall_seconds={cfg_blob['wall_seconds']:.1f}\n")
        if not summary_df.empty:
            f.write("\n--- mean_nll by (eval_group, model_variant, condition) ---\n")
            piv = summary_df.pivot_table(
                index=["eval_group", "condition"],
                columns="model_variant",
                values="mean_delta_nll_vs_correct",
            )
            f.write(piv.to_string())
            f.write("\n")

    logger.info(
        "PROBE DONE family={} domain={} seed={} wall={:.1f}s",
        args.family,
        args.domain,
        args.seed,
        time.time() - t0,
    )


if __name__ == "__main__":
    try:
        main()
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        raise
