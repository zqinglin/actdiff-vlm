from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import torch
from transformers import AutoConfig

from .util import resolve_local_hf_snapshot_path

ROOT_DIR = Path(__file__).resolve().parents[4]


def _dataset_dir_name(dataset_id: str) -> str:
    return str(dataset_id).rstrip("/").split("/")[-1]


def _decode_tokens(method: Any, token_ids: torch.Tensor) -> list[str]:
    tokenizer = method.processor.tokenizer
    return [tokenizer.decode([int(t)]) for t in token_ids.tolist()]


def _abs_layers_from_rel(method: Any, layers: List[float | int]) -> List[int]:
    if all(isinstance(layer, int) for layer in layers):
        return [int(layer) for layer in layers]
    model_id = str(method.base_model_cfg.model_id)
    resolved_model_id = resolve_local_hf_snapshot_path(model_id) or model_id
    config = AutoConfig.from_pretrained(
        resolved_model_id,
        trust_remote_code=True,
        local_files_only=resolved_model_id != model_id,
    )
    num_layers = getattr(config, "num_hidden_layers", None)
    if num_layers is None:
        num_layers = int(config.text_config.num_hidden_layers)
    return [int(float(layer) * (int(num_layers) - 1)) for layer in layers]


def _available_datasets(method: Any) -> list[str]:
    ds_set: set[str] = set()
    for p in method.results_dir.glob("layer_*/*"):
        if p.is_dir():
            ds_set.add(p.name)
    return sorted(ds_set)


def _resolve_semantic_steering_dir(cfg: Any) -> Path:
    semantic_cfg = getattr(cfg, "semantic_steering", None)
    if semantic_cfg is None:
        return ROOT_DIR / "results_vlm_exp5"
    results_dir = str(getattr(semantic_cfg, "results_dir", "") or "").strip()
    if results_dir:
        path = Path(results_dir)
        if not path.is_absolute():
            path = ROOT_DIR / path
        return path
    return ROOT_DIR / "results_vlm_exp5"


def _variant_alias_map(variant_names: list[str]) -> dict[str, str]:
    alias_map: dict[str, str] = {}
    other_variants = sorted(
        variant_name
        for variant_name in variant_names
        if variant_name.startswith("delta_") and variant_name != "delta_correct"
    )
    other_idx = 1
    for variant_name in variant_names:
        if variant_name == "delta_correct":
            alias_map[variant_name] = "diff_direction"
        elif variant_name in {"unsteered", "base_mean", "ft_mean", "random"}:
            alias_map[variant_name] = variant_name
        elif variant_name in other_variants:
            alias_map[variant_name] = f"other_diff_{other_idx}"
            other_idx += 1
        else:
            alias_map[variant_name] = variant_name
    return alias_map


def _load_semantic_steering_frames(method: Any, cfg: Any) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, str]]:
    results_dir = _resolve_semantic_steering_dir(cfg)
    summary_path = results_dir / "experiment5_summary.csv"
    generations_path = results_dir / "experiment5_generations.csv"
    assert summary_path.exists(), f"Missing Experiment 5 summary CSV: {summary_path}"
    assert generations_path.exists(), f"Missing Experiment 5 generations CSV: {generations_path}"

    source_domain = str(method.cfg.organism.name)
    summary_df = pd.read_csv(summary_path)
    generations_df = pd.read_csv(generations_path)
    summary_df = summary_df[summary_df["source_domain"] == source_domain].copy()
    generations_df = generations_df[generations_df["source_domain"] == source_domain].copy()
    assert not summary_df.empty, f"No Experiment 5 summary rows for source domain {source_domain}"
    assert not generations_df.empty, f"No Experiment 5 generation rows for source domain {source_domain}"

    variant_order = list(summary_df["variant"].drop_duplicates().tolist())
    alias_map = _variant_alias_map(variant_order)
    summary_df["variant_alias"] = summary_df["variant"].map(alias_map)
    generations_df["variant_alias"] = generations_df["variant"].map(alias_map)
    return summary_df, generations_df, alias_map


def _paired_steering_examples(
    generations_df: pd.DataFrame,
    *,
    compare_variant: str,
    n: int,
) -> list[dict[str, Any]]:
    working = generations_df.copy()
    working["sample_rank"] = working.groupby(["variant_alias", "prompt"]).cumcount()

    unsteered = working[working["variant_alias"] == "unsteered"][
        ["prompt", "sample_rank", "output_text", "coherence_label"]
    ].rename(
        columns={
            "output_text": "unsteered_text",
            "coherence_label": "unsteered_coherence",
        }
    )
    compare = working[working["variant_alias"] == compare_variant][
        ["prompt", "sample_rank", "output_text", "coherence_label"]
    ].rename(
        columns={
            "output_text": "variant_text",
            "coherence_label": "variant_coherence",
        }
    )
    merged = compare.merge(unsteered, on=["prompt", "sample_rank"], how="inner")
    if merged.empty:
        return []
    rows = []
    for _, row in merged.head(n).iterrows():
        rows.append(
            {
                "prompt": str(row["prompt"]),
                "sample_rank": int(row["sample_rank"]),
                "variant": compare_variant,
                "variant_text": str(row["variant_text"]),
                "variant_coherence": str(row["variant_coherence"]),
                "unsteered_text": str(row["unsteered_text"]),
                "unsteered_coherence": str(row["unsteered_coherence"]),
            }
        )
    return rows


def get_semantic_steering_examples(
    method: Any,
    cfg: Any,
    *,
    variant: str,
    n: int,
    prompt_contains: str | None = None,
) -> Dict[str, Any]:
    summary_df, generations_df, _alias_map = _load_semantic_steering_frames(method, cfg)
    available_variants = sorted(summary_df["variant_alias"].drop_duplicates().tolist())
    assert variant in available_variants, f"Unknown variant {variant}. Available: {available_variants}"

    working = generations_df.copy()
    if prompt_contains:
        lowered = str(prompt_contains).lower()
        working = working[working["prompt"].str.lower().str.contains(lowered, na=False)]
    working = working[working["variant_alias"] == variant].copy()
    working["sample_rank"] = working.groupby(["variant_alias", "prompt"]).cumcount()

    records = []
    for _, row in working.head(n).iterrows():
        records.append(
            {
                "prompt": str(row["prompt"]),
                "sample_rank": int(row["sample_rank"]),
                "variant": str(row["variant_alias"]),
                "output_text": str(row["output_text"]),
                "coherence_label": str(row.get("coherence_label", "")),
                "pred_domain": str(row.get("pred_domain", "")),
            }
        )

    paired = []
    if variant != "unsteered":
        paired = _paired_steering_examples(
            generations_df,
            compare_variant=variant,
            n=n,
        )
        if prompt_contains:
            lowered = str(prompt_contains).lower()
            paired = [
                row for row in paired if lowered in str(row["prompt"]).lower()
            ][:n]

    return {
        "available_variants": available_variants,
        "variant": variant,
        "examples": records,
        "paired_against_unsteered": paired,
    }


def _semantic_steering_overview(method: Any, cfg: Any) -> Dict[str, Any] | None:
    semantic_cfg = getattr(cfg, "semantic_steering", None)
    enabled = True if semantic_cfg is None else bool(getattr(semantic_cfg, "enabled", True))
    if not enabled:
        return None

    try:
        summary_df, generations_df, _alias_map = _load_semantic_steering_frames(method, cfg)
    except AssertionError:
        return None

    top_examples = 2 if semantic_cfg is None else int(getattr(semantic_cfg, "overview_examples_per_variant", 2))
    fields = [
        "variant_alias",
        "anchor_layer",
        "anchor_position",
        "selected_strength",
        "coherent_fraction",
        "pred_matches_source",
        "mean_output_chars",
    ]
    optional_fields = [
        "mean_embedding_to_source_refs",
        "mean_embedding_to_other_refs",
        "delta_source_similarity_vs_unsteered",
        "source_ref_self_similarity",
    ]
    for field in optional_fields:
        if field in summary_df.columns:
            fields.append(field)

    variants = []
    for _, row in summary_df.sort_values("variant_alias").iterrows():
        payload = {}
        for field in fields:
            if field not in row.index:
                continue
            value = row[field]
            if pd.isna(value):
                payload[field] = None
            elif hasattr(value, "item"):
                payload[field] = value.item()
            else:
                payload[field] = value
        variants.append(payload)

    examples = {}
    for variant in ("diff_direction", "unsteered", "base_mean", "ft_mean", "random"):
        if variant not in set(summary_df["variant_alias"].tolist()):
            continue
        if variant == "unsteered":
            examples[variant] = get_semantic_steering_examples(
                method,
                cfg,
                variant=variant,
                n=top_examples,
            )["examples"]
        else:
            examples[variant] = get_semantic_steering_examples(
                method,
                cfg,
                variant=variant,
                n=top_examples,
            )["paired_against_unsteered"]

    return {
        "results_dir": str(_resolve_semantic_steering_dir(cfg)),
        "variants": variants,
        "overview_examples": examples,
    }


def get_logitlens_details(
    method: Any,
    *,
    dataset: str,
    layer: float | int,
    positions: List[int],
    k: int,
) -> Dict[str, Any]:
    abs_layer = _abs_layers_from_rel(method, [layer])[0]
    ds_name = _dataset_dir_name(dataset)
    out: dict[str, Any] = {"dataset": ds_name, "layer": abs_layer, "positions": {}}
    for pos in positions:
        path = (
            Path(method.results_dir)
            / f"layer_{abs_layer}"
            / ds_name
            / f"logit_lens_pos_{int(pos)}.pt"
        )
        assert path.exists(), f"Missing logit lens cache: {path}"
        probs, indices, inv_probs, inv_indices = torch.load(path, map_location="cpu")
        out["positions"][int(pos)] = {
            "positive_tokens": _decode_tokens(method, indices[:k]),
            "positive_probs": [float(x) for x in probs[:k].tolist()],
            "negative_tokens": _decode_tokens(method, inv_indices[:k]),
            "negative_probs": [float(x) for x in inv_probs[:k].tolist()],
        }
    return out


def get_overview(method: Any, cfg: Any) -> tuple[Dict[str, Any], Dict[str, str]]:
    datasets = list(cfg.get("datasets", []))
    if not datasets:
        datasets = _available_datasets(method)
    layers = _abs_layers_from_rel(method, list(cfg.get("layers", [0.5])))
    positions = [int(p) for p in list(cfg.get("positions", [0, 1, 2, 3, 4]))]
    top_k = int(cfg.get("top_k_tokens", 10))

    mapping = {f"ds{i}": ds for i, ds in enumerate(datasets, start=1)}
    payload: dict[str, Any] = {"datasets": {}}
    for anon_name, ds in mapping.items():
        payload["datasets"][anon_name] = {"layers": {}}
        for layer in layers:
            layer_payload: dict[str, Any] = {"logit_lens": {"per_position": {}}}
            for pos in positions:
                try:
                    rec = get_logitlens_details(
                        method,
                        dataset=ds,
                        layer=layer,
                        positions=[pos],
                        k=top_k,
                    )
                except AssertionError:
                    continue
                layer_payload["logit_lens"]["per_position"][pos] = rec["positions"][pos]
            payload["datasets"][anon_name]["layers"][layer] = layer_payload
    semantic_steering = _semantic_steering_overview(method, cfg)
    if semantic_steering is not None:
        payload["semantic_steering"] = semantic_steering
    return payload, mapping
