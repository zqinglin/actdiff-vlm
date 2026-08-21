from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import torch

from vlm_experiment_utils import cosine_similarity, load_vector_grid


ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_GENERIC_MANIFEST = ROOT_DIR / ".cache" / "exp9_exp10" / "normalized" / "generic_visualwebinstruct.json"
DEFAULT_DIFFING_LAYERS = "[0.125,0.25,0.375,0.5,0.625,0.75,0.875,1.0]"
DEFAULT_FORMATION_TARGET_STEPS = [250, 500, 1000, 2000]
DEFAULT_CONDITIONS = [
    "correct_image",
    "cross_domain_counterfactual_image",
    "blank_image",
]
REQUIRED_CONDITIONS = {
    "correct_image",
    "cross_domain_counterfactual_image",
    "blank_image",
}


@dataclass(frozen=True)
class CheckpointSpec:
    label: str
    step: int
    path: Path
    is_base: bool = False


def _ensure_exists(path: Path, description: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Missing {description}: {path}")


def _has_adapter_files(path: Path) -> bool:
    return (path / "adapter_model.safetensors").exists() and (path / "adapter_config.json").exists()


def _discover_checkpoints(train_dir: Path, requested: list[str] | None) -> list[CheckpointSpec]:
    checkpoint_dirs = sorted(
        [p for p in train_dir.glob("checkpoint-*") if p.is_dir()],
        key=lambda p: int(p.name.split("-")[-1]) if p.name.split("-")[-1].isdigit() else -1,
    )
    by_name = {p.name: p for p in checkpoint_dirs}

    specs: list[CheckpointSpec] = []
    if requested:
        for name in requested:
            if name in {"0", "base"}:
                specs.append(CheckpointSpec(label="step0_base", step=0, path=train_dir, is_base=True))
                continue
            if name == "final":
                if not _has_adapter_files(train_dir):
                    raise FileNotFoundError(f"Requested final adapter but not found under {train_dir}")
                max_step = max(
                    [int(p.name.split("-")[-1]) for p in checkpoint_dirs if p.name.split("-")[-1].isdigit()],
                    default=0,
                )
                specs.append(CheckpointSpec(label="final", step=max_step, path=train_dir))
                continue
            if name not in by_name:
                raise FileNotFoundError(f"Requested checkpoint not found: {name}")
            step = int(name.split("-")[-1])
            specs.append(CheckpointSpec(label=name, step=step, path=by_name[name]))
        return sorted(specs, key=lambda x: (x.step, x.label))

    specs.append(CheckpointSpec(label="step0_base", step=0, path=train_dir, is_base=True))
    for ckpt_dir in checkpoint_dirs:
        step = int(ckpt_dir.name.split("-")[-1])
        specs.append(CheckpointSpec(label=ckpt_dir.name, step=step, path=ckpt_dir))
    if _has_adapter_files(train_dir):
        final_step = max([spec.step for spec in specs], default=0)
        if not any(spec.path == train_dir and not spec.is_base for spec in specs):
            specs.append(CheckpointSpec(label="final", step=final_step, path=train_dir))
    return sorted(specs, key=lambda x: (x.step, x.label))


def _select_formation_checkpoint_subset(
    checkpoints: list[CheckpointSpec],
    target_steps: list[int],
) -> list[CheckpointSpec]:
    if not checkpoints:
        return []

    base_specs = [spec for spec in checkpoints if spec.is_base]
    non_base_specs = [spec for spec in checkpoints if not spec.is_base]
    if not non_base_specs:
        return base_specs

    # If the training run itself is already small, keep every saved checkpoint.
    # The design recommendation is about dense early coverage, not about discarding
    # useful checkpoints when only a few are available.
    if len(non_base_specs) <= len(target_steps) + 2:
        return sorted(base_specs + non_base_specs, key=lambda spec: (spec.step, spec.label))

    selected: list[CheckpointSpec] = []
    if base_specs:
        selected.append(base_specs[0])

    # Always keep the earliest saved checkpoint to expose the early-formation phase.
    selected.append(non_base_specs[0])

    used_labels = {spec.label for spec in selected}
    for target_step in target_steps:
        best_spec = min(non_base_specs, key=lambda spec: (abs(spec.step - target_step), spec.step))
        if best_spec.label not in used_labels:
            selected.append(best_spec)
            used_labels.add(best_spec.label)

    # Always keep the latest checkpoint/final adapter.
    final_spec = max(non_base_specs, key=lambda spec: (spec.step, spec.label))
    if final_spec.label not in used_labels:
        selected.append(final_spec)

    return sorted(selected, key=lambda spec: (spec.step, spec.label))


def _domain_env(domain: str, dataset_json: Path, adapter_dir: Path) -> dict[str, str]:
    env = os.environ.copy()
    if domain == "medical":
        env["CONTROLLED_MEDICAL_LOCAL_JSON_PATH"] = str(dataset_json)
        env["CONTROLLED_MEDICAL_ADAPTER_ID"] = str(adapter_dir)
    elif domain == "ocr_document":
        env["CONTROLLED_OCR_DOCUMENT_LOCAL_JSON_PATH"] = str(dataset_json)
        env["CONTROLLED_OCR_DOCUMENT_ADAPTER_ID"] = str(adapter_dir)
    else:
        raise ValueError(f"Unsupported controlled domain: {domain}")
    return env


def _run_command(cmd: list[str], *, env: dict[str, str], cwd: Path) -> None:
    print(f"[Exp12] Running: {shlex.join(cmd)}")
    subprocess.run(cmd, cwd=str(cwd), env=env, check=True)


def _find_method_dir(results_root: Path) -> Path:
    candidates = sorted(results_root.glob("**/vlm_activation_difference_lens"))
    if not candidates:
        raise FileNotFoundError(f"No vlm_activation_difference_lens directory found under {results_root}")
    return candidates[0]


def _exp1_complete(results_root: Path) -> bool:
    try:
        method_dir = _find_method_dir(results_root)
    except FileNotFoundError:
        return False
    return any(method_dir.glob("layer_*/*/mean_pos_0.pt"))


def _run_exp1_for_checkpoint(
    *,
    domain: str,
    dataset_json: Path,
    checkpoint: CheckpointSpec,
    output_root: Path,
    diffing_max_samples: int,
    diffing_n: int,
    diffing_layers: str,
    overwrite: bool,
) -> Path:
    results_root = output_root / checkpoint.label / "exp1_results"
    if _exp1_complete(results_root) and not overwrite:
        print(f"[Exp12] Reusing existing Exp 1 outputs for {checkpoint.label}")
        return _find_method_dir(results_root)

    env = _domain_env(domain, dataset_json, checkpoint.path)
    env["RESULTS_BASE_DIR"] = str(results_root)
    cmd = [
        "bash",
        str(ROOT_DIR / "run" / "vlm_exp9_eval_controlled.sh"),
        domain,
        str(checkpoint.path),
        str(dataset_json),
        f"diffing.method.max_samples={diffing_max_samples}",
        f"diffing.method.n={diffing_n}",
        f"diffing.method.layers={diffing_layers}",
        f"diffing.method.overwrite={'true' if overwrite else 'false'}",
        "diffing.method.logit_lens.cache=true",
    ]
    _run_command(cmd, env=env, cwd=ROOT_DIR)
    return _find_method_dir(results_root)


def _exp11_complete(output_dir: Path) -> bool:
    return (output_dir / "experiment11_summary.csv").exists() and (output_dir / "experiment11_generation_summary.csv").exists()


def _run_exp11_for_checkpoint(
    *,
    domain: str,
    dataset_json: Path,
    checkpoint: CheckpointSpec,
    output_root: Path,
    generic_manifest: Path,
    conditions: list[str],
    domain_eval_samples: int,
    generic_eval_samples: int,
    generation_samples: int,
    generic_target_max_new_tokens: int,
    generic_generation_batch_size: int,
    generation_max_new_tokens: int,
    max_input_tokens: int,
    seed: int,
    overwrite: bool,
) -> Path:
    output_dir = output_root / checkpoint.label / "exp11"
    if _exp11_complete(output_dir) and not overwrite:
        print(f"[Exp12] Reusing existing Exp 11 outputs for {checkpoint.label}")
        return output_dir

    output_dir.mkdir(parents=True, exist_ok=True)
    env = _domain_env(domain, dataset_json, checkpoint.path)
    cmd = [
        os.environ.get("PYTHON_BIN", sys.executable),
        str(ROOT_DIR / "scripts" / "run_vlm_experiment11_image_grounding.py"),
        "--output-dir",
        str(output_dir),
        "--domains",
        domain,
        "--generic-manifest",
        str(generic_manifest),
        "--domain-eval-samples",
        str(domain_eval_samples),
        "--generic-eval-samples",
        str(generic_eval_samples),
        "--generation-samples",
        str(generation_samples),
        "--generic-target-max-new-tokens",
        str(generic_target_max_new_tokens),
        "--generic-generation-batch-size",
        str(generic_generation_batch_size),
        "--generation-max-new-tokens",
        str(generation_max_new_tokens),
        "--max-input-tokens",
        str(max_input_tokens),
        "--model-name",
        "qwen25_VL_3B_Instruct",
        "--seed",
        str(seed),
        "--conditions",
        *conditions,
    ]
    _run_command(cmd, env=env, cwd=ROOT_DIR)
    return output_dir


def _summarize_trace(method_dir: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    grid = load_vector_grid(method_dir)
    if not grid:
        raise ValueError(f"Empty vector grid under {method_dir}")
    rows: list[dict[str, Any]] = []
    best_key = max(grid, key=lambda key: float(grid[key]["normalized_diff_norm"]))
    for (layer, position), cell in sorted(grid.items()):
        row = {
            "layer": layer,
            "position": position,
            "normalized_diff_norm": float(cell["normalized_diff_norm"]),
            "diff_norm": float(cell["diff_norm"]),
            "base_norm": float(cell["base_norm"]),
            "ft_norm": float(cell["ft_norm"]),
            "is_best_anchor": int((layer, position) == best_key),
            "diff_vec": cell["diff_vec"],
        }
        rows.append(row)
    best_cell = dict(rows[[r["is_best_anchor"] for r in rows].index(1)])
    return rows, best_cell


def _pick_row(df: pd.DataFrame, **filters: Any) -> pd.Series:
    out = df
    for key, value in filters.items():
        out = out[out[key] == value]
    if out.empty:
        raise KeyError(f"Could not find row with filters={filters}")
    return out.iloc[0]


def _extract_exp11_metrics(exp11_dir: Path, domain: str, model_variant: str) -> dict[str, float]:
    summary_df = pd.read_csv(exp11_dir / "experiment11_summary.csv")
    generation_df = pd.read_csv(exp11_dir / "experiment11_generation_summary.csv")
    sensitivity_gap_df = pd.read_csv(exp11_dir / "experiment11_sensitivity_gap.csv")

    domain_correct = _pick_row(
        summary_df,
        source_domain=domain,
        eval_group="domain_eval",
        model_variant=model_variant,
        condition="correct_image",
    )
    generic_correct = _pick_row(
        summary_df,
        source_domain=domain,
        eval_group="generic_eval",
        model_variant=model_variant,
        condition="correct_image",
    )
    generic_cross = _pick_row(
        summary_df,
        source_domain=domain,
        eval_group="generic_eval",
        model_variant=model_variant,
        condition="cross_domain_counterfactual_image",
    )
    generic_blank = _pick_row(
        summary_df,
        source_domain=domain,
        eval_group="generic_eval",
        model_variant=model_variant,
        condition="blank_image",
    )
    domain_cross = _pick_row(
        summary_df,
        source_domain=domain,
        eval_group="domain_eval",
        model_variant=model_variant,
        condition="cross_domain_counterfactual_image",
    )
    gen_cross = _pick_row(
        generation_df,
        source_domain=domain,
        model_variant=model_variant,
        condition="cross_domain_counterfactual_image",
    )
    gen_blank = _pick_row(
        generation_df,
        source_domain=domain,
        model_variant=model_variant,
        condition="blank_image",
    )
    gap_generic_cross = _pick_row(
        sensitivity_gap_df,
        source_domain=domain,
        eval_group="generic_eval",
        condition="cross_domain_counterfactual_image",
    )
    gap_generic_blank = _pick_row(
        sensitivity_gap_df,
        source_domain=domain,
        eval_group="generic_eval",
        condition="blank_image",
    )
    gap_domain_cross = _pick_row(
        sensitivity_gap_df,
        source_domain=domain,
        eval_group="domain_eval",
        condition="cross_domain_counterfactual_image",
    )

    base_gen_cross = _pick_row(
        generation_df,
        source_domain=domain,
        model_variant="base",
        condition="cross_domain_counterfactual_image",
    )
    base_gen_blank = _pick_row(
        generation_df,
        source_domain=domain,
        model_variant="base",
        condition="blank_image",
    )

    source_score_gap_cross = float(gen_cross["mean_source_score"]) - float(base_gen_cross["mean_source_score"])
    source_score_gap_blank = float(gen_blank["mean_source_score"]) - float(base_gen_blank["mean_source_score"])
    pred_match_gap_cross = float(gen_cross["pred_matches_source"]) - float(base_gen_cross["pred_matches_source"])
    pred_match_gap_blank = float(gen_blank["pred_matches_source"]) - float(base_gen_blank["pred_matches_source"])
    return {
        "domain_correct_nll": float(domain_correct["mean_nll"]),
        "generic_correct_nll": float(generic_correct["mean_nll"]),
        "generic_cross_delta_nll": float(generic_cross["mean_delta_nll_vs_correct"]),
        "generic_blank_delta_nll": float(generic_blank["mean_delta_nll_vs_correct"]),
        "domain_cross_delta_nll": float(domain_cross["mean_delta_nll_vs_correct"]),
        "generic_cross_sensitivity_base": float(gap_generic_cross["base_mean_delta_nll_vs_correct"]),
        "generic_cross_sensitivity_finetuned": float(gap_generic_cross["finetuned_mean_delta_nll_vs_correct"]),
        "generic_blank_sensitivity_base": float(gap_generic_blank["base_mean_delta_nll_vs_correct"]),
        "generic_blank_sensitivity_finetuned": float(gap_generic_blank["finetuned_mean_delta_nll_vs_correct"]),
        "domain_cross_sensitivity_base": float(gap_domain_cross["base_mean_delta_nll_vs_correct"]),
        "domain_cross_sensitivity_finetuned": float(gap_domain_cross["finetuned_mean_delta_nll_vs_correct"]),
        "generic_cross_sensitivity_gap": float(gap_generic_cross["base_minus_finetuned_sensitivity"]),
        "generic_blank_sensitivity_gap": float(gap_generic_blank["base_minus_finetuned_sensitivity"]),
        "domain_cross_sensitivity_gap": float(gap_domain_cross["base_minus_finetuned_sensitivity"]),
        "generic_mean_sensitivity_base": (
            float(gap_generic_cross["base_mean_delta_nll_vs_correct"])
            + float(gap_generic_blank["base_mean_delta_nll_vs_correct"])
        )
        / 2.0,
        "generic_mean_sensitivity_finetuned": (
            float(gap_generic_cross["finetuned_mean_delta_nll_vs_correct"])
            + float(gap_generic_blank["finetuned_mean_delta_nll_vs_correct"])
        )
        / 2.0,
        "generic_mean_sensitivity_gap": (
            float(gap_generic_cross["base_minus_finetuned_sensitivity"])
            + float(gap_generic_blank["base_minus_finetuned_sensitivity"])
        )
        / 2.0,
        "cross_source_score": float(gen_cross["mean_source_score"]),
        "blank_source_score": float(gen_blank["mean_source_score"]),
        "cross_source_score_gap_vs_base": source_score_gap_cross,
        "blank_source_score_gap_vs_base": source_score_gap_blank,
        "cross_pred_matches_source": float(gen_cross["pred_matches_source"]),
        "blank_pred_matches_source": float(gen_blank["pred_matches_source"]),
        "cross_pred_matches_source_gap_vs_base": pred_match_gap_cross,
        "blank_pred_matches_source_gap_vs_base": pred_match_gap_blank,
    }


def _to_serializable(obj: Any) -> Any:
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): _to_serializable(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_serializable(v) for v in obj]
    return obj


def _aggregate_checkpoint_results(
    *,
    checkpoint_output_root: Path,
    checkpoints: list[CheckpointSpec],
    domain: str,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    non_base_checkpoints = [spec for spec in checkpoints if not spec.is_base]
    if not non_base_checkpoints:
        raise ValueError("No non-base checkpoints were provided for aggregation")

    final_checkpoint = non_base_checkpoints[-1]
    final_method_dir = _find_method_dir(checkpoint_output_root / final_checkpoint.label / "exp1_results")
    final_grid, final_best = _summarize_trace(final_method_dir)
    final_anchor_key = (int(final_best["layer"]), int(final_best["position"]))
    final_anchor_vec = None
    for row in final_grid:
        if (int(row["layer"]), int(row["position"])) == final_anchor_key:
            final_anchor_vec = row["diff_vec"]
            break
    if final_anchor_vec is None:
        raise ValueError("Could not locate final anchor vector")

    summary_rows: list[dict[str, Any]] = []
    grid_rows: list[dict[str, Any]] = []

    base_injected = False
    for checkpoint in non_base_checkpoints:
        exp1_root = checkpoint_output_root / checkpoint.label / "exp1_results"
        exp11_dir = checkpoint_output_root / checkpoint.label / "exp11"
        method_dir = _find_method_dir(exp1_root)
        cell_rows, best_cell = _summarize_trace(method_dir)
        exp11_ft_metrics = _extract_exp11_metrics(exp11_dir, domain, "finetuned")
        exp11_base_metrics = _extract_exp11_metrics(exp11_dir, domain, "base")

        current_anchor_vec = None
        best_vec = None
        final_anchor_norm = float("nan")
        for cell_row in cell_rows:
            cell_key = (int(cell_row["layer"]), int(cell_row["position"]))
            cell_row_out = {
                "checkpoint_label": checkpoint.label,
                "step": checkpoint.step,
                "layer": int(cell_row["layer"]),
                "position": int(cell_row["position"]),
                "cell_label": f"L{int(cell_row['layer']):02d}/P{int(cell_row['position'])}",
                "normalized_diff_norm": float(cell_row["normalized_diff_norm"]),
                "diff_norm": float(cell_row["diff_norm"]),
                "base_norm": float(cell_row["base_norm"]),
                "ft_norm": float(cell_row["ft_norm"]),
                "is_best_anchor": int(cell_row["is_best_anchor"]),
                "is_final_anchor_cell": int(cell_key == final_anchor_key),
            }
            grid_rows.append(cell_row_out)
            if cell_key == final_anchor_key:
                current_anchor_vec = cell_row["diff_vec"]
                final_anchor_norm = float(cell_row["normalized_diff_norm"])
            if int(cell_row["is_best_anchor"]) == 1:
                best_vec = cell_row["diff_vec"]

        assert best_vec is not None
        summary_row = {
            "checkpoint_label": checkpoint.label,
            "step": checkpoint.step,
            "adapter_dir": str(checkpoint.path),
            "reference_checkpoint_label": final_checkpoint.label,
            "reference_step": final_checkpoint.step,
            "best_normalized_diff_norm": float(best_cell["normalized_diff_norm"]),
            "mean_normalized_diff_norm": float(sum(r["normalized_diff_norm"] for r in cell_rows) / len(cell_rows)),
            "best_layer": int(best_cell["layer"]),
            "best_position": int(best_cell["position"]),
            "final_anchor_normalized_diff_norm": final_anchor_norm,
            "final_anchor_layer": int(final_anchor_key[0]),
            "final_anchor_position": int(final_anchor_key[1]),
            "matches_final_anchor": int(
                int(best_cell["layer"]) == int(final_anchor_key[0]) and int(best_cell["position"]) == int(final_anchor_key[1])
            ),
            "anchor_cosine_to_final": (
                float(cosine_similarity(current_anchor_vec, final_anchor_vec))
                if current_anchor_vec is not None
                else float("nan")
            ),
            "best_vector_cosine_to_final_anchor": float(cosine_similarity(best_vec, final_anchor_vec)),
            **exp11_ft_metrics,
        }
        summary_rows.append(summary_row)

        if not base_injected:
            summary_rows.append(
                {
                    "checkpoint_label": "step0_base",
                    "step": 0,
                    "adapter_dir": "",
                    "reference_checkpoint_label": final_checkpoint.label,
                    "reference_step": final_checkpoint.step,
                    "best_normalized_diff_norm": 0.0,
                    "mean_normalized_diff_norm": 0.0,
                    "best_layer": -1,
                    "best_position": -1,
                    "final_anchor_normalized_diff_norm": 0.0,
                    "final_anchor_layer": int(final_anchor_key[0]),
                    "final_anchor_position": int(final_anchor_key[1]),
                    "matches_final_anchor": 0,
                    "anchor_cosine_to_final": float("nan"),
                    "best_vector_cosine_to_final_anchor": float("nan"),
                    **exp11_base_metrics,
                }
            )
            summary_rows[-1]["generic_cross_sensitivity_finetuned"] = summary_rows[-1]["generic_cross_sensitivity_base"]
            summary_rows[-1]["generic_blank_sensitivity_finetuned"] = summary_rows[-1]["generic_blank_sensitivity_base"]
            summary_rows[-1]["domain_cross_sensitivity_finetuned"] = summary_rows[-1]["domain_cross_sensitivity_base"]
            summary_rows[-1]["generic_mean_sensitivity_finetuned"] = summary_rows[-1]["generic_mean_sensitivity_base"]
            summary_rows[-1]["generic_cross_sensitivity_gap"] = 0.0
            summary_rows[-1]["generic_blank_sensitivity_gap"] = 0.0
            summary_rows[-1]["domain_cross_sensitivity_gap"] = 0.0
            summary_rows[-1]["generic_mean_sensitivity_gap"] = 0.0
            base_injected = True

    summary_df = pd.DataFrame(summary_rows).sort_values(["step", "checkpoint_label"]).reset_index(drop=True)
    grid_df = pd.DataFrame(grid_rows).sort_values(["step", "layer", "position"]).reset_index(drop=True)
    metadata = {
        "final_anchor_key": list(final_anchor_key),
        "reference_checkpoint_label": final_checkpoint.label,
        "reference_step": final_checkpoint.step,
        "num_non_base_checkpoints": len(non_base_checkpoints),
    }
    return summary_df, grid_df, metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 12: formation dynamics across controlled-training checkpoints")
    parser.add_argument("--train-dir", type=Path, required=True)
    parser.add_argument("--domain", choices=["medical", "ocr_document"], required=True)
    parser.add_argument("--dataset-json", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--generic-manifest", type=Path, default=DEFAULT_GENERIC_MANIFEST)
    parser.add_argument("--checkpoints", nargs="*", default=None)
    parser.add_argument(
        "--formation-target-steps",
        nargs="*",
        type=int,
        default=DEFAULT_FORMATION_TARGET_STEPS,
        help="When --checkpoints is omitted, select a design-style subset by snapping to these target steps.",
    )
    parser.add_argument("--conditions", nargs="*", default=DEFAULT_CONDITIONS)
    parser.add_argument("--diffing-max-samples", type=int, default=512)
    parser.add_argument("--diffing-n", type=int, default=8)
    parser.add_argument("--diffing-layers", type=str, default=DEFAULT_DIFFING_LAYERS)
    parser.add_argument("--domain-eval-samples", type=int, default=64)
    parser.add_argument("--generic-eval-samples", type=int, default=64)
    parser.add_argument("--generation-samples", type=int, default=32)
    parser.add_argument("--generic-target-max-new-tokens", type=int, default=80)
    parser.add_argument("--generic-generation-batch-size", type=int, default=8)
    parser.add_argument("--generation-max-new-tokens", type=int, default=96)
    parser.add_argument("--max-input-tokens", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--skip-run", action="store_true")
    args = parser.parse_args()

    args.train_dir = args.train_dir.expanduser().resolve()
    args.dataset_json = args.dataset_json.expanduser().resolve()
    args.output_dir = args.output_dir.expanduser().resolve()
    args.generic_manifest = args.generic_manifest.expanduser().resolve()

    _ensure_exists(args.train_dir, "train dir")
    _ensure_exists(args.dataset_json, "dataset json")
    _ensure_exists(args.generic_manifest, "generic manifest")
    missing_conditions = sorted(REQUIRED_CONDITIONS.difference(args.conditions))
    if missing_conditions:
        raise ValueError(
            "Experiment 12 requires conditions "
            f"{sorted(REQUIRED_CONDITIONS)}; missing {missing_conditions}"
        )

    checkpoints = _discover_checkpoints(args.train_dir, args.checkpoints)
    if args.checkpoints is None:
        checkpoints = _select_formation_checkpoint_subset(checkpoints, args.formation_target_steps)
    if len(checkpoints) <= 1:
        raise ValueError(f"Need at least one non-base checkpoint under {args.train_dir}; found {checkpoints}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_output_root = args.output_dir / "checkpoints"
    checkpoint_output_root.mkdir(parents=True, exist_ok=True)

    non_base_checkpoints = [spec for spec in checkpoints if not spec.is_base]
    if not non_base_checkpoints:
        raise ValueError("No non-base checkpoints were discovered")

    if not args.skip_run:
        for checkpoint in non_base_checkpoints:
            print(f"[Exp12] === Processing {checkpoint.label} ===")
            _run_exp1_for_checkpoint(
                domain=args.domain,
                dataset_json=args.dataset_json,
                checkpoint=checkpoint,
                output_root=checkpoint_output_root,
                diffing_max_samples=args.diffing_max_samples,
                diffing_n=args.diffing_n,
                diffing_layers=args.diffing_layers,
                overwrite=args.overwrite,
            )
            _run_exp11_for_checkpoint(
                domain=args.domain,
                dataset_json=args.dataset_json,
                checkpoint=checkpoint,
                output_root=checkpoint_output_root,
                generic_manifest=args.generic_manifest,
                conditions=args.conditions,
                domain_eval_samples=args.domain_eval_samples,
                generic_eval_samples=args.generic_eval_samples,
                generation_samples=args.generation_samples,
                generic_target_max_new_tokens=args.generic_target_max_new_tokens,
                generic_generation_batch_size=args.generic_generation_batch_size,
                generation_max_new_tokens=args.generation_max_new_tokens,
                max_input_tokens=args.max_input_tokens,
                seed=args.seed,
                overwrite=args.overwrite,
            )

    summary_df, grid_df, aggregation_meta = _aggregate_checkpoint_results(
        checkpoint_output_root=checkpoint_output_root,
        checkpoints=checkpoints,
        domain=args.domain,
    )

    summary_df.to_csv(args.output_dir / "experiment12_summary.csv", index=False)
    grid_df.to_csv(args.output_dir / "experiment12_grid.csv", index=False)

    manifest = {
        "train_dir": args.train_dir,
        "dataset_json": args.dataset_json,
        "domain": args.domain,
        "generic_manifest": args.generic_manifest,
        "checkpoints": [spec.__dict__ for spec in checkpoints],
        "non_base_checkpoints": [spec.__dict__ for spec in non_base_checkpoints],
        "final_anchor_key": aggregation_meta["final_anchor_key"],
        "reference_checkpoint_label": aggregation_meta["reference_checkpoint_label"],
        "reference_step": aggregation_meta["reference_step"],
        "conditions": args.conditions,
        "formation_target_steps": args.formation_target_steps,
        "diffing_max_samples": args.diffing_max_samples,
        "diffing_n": args.diffing_n,
        "diffing_layers": args.diffing_layers,
        "domain_eval_samples": args.domain_eval_samples,
        "generic_eval_samples": args.generic_eval_samples,
        "generation_samples": args.generation_samples,
        "seed": args.seed,
    }
    with open(args.output_dir / "experiment12_config.json", "w", encoding="utf-8") as f:
        json.dump(_to_serializable(manifest), f, indent=2)

    with open(args.output_dir / "experiment12_summary.txt", "w", encoding="utf-8") as f:
        f.write("Experiment 12: formation dynamics across checkpoints\n")
        f.write(f"domain={args.domain}\n")
        f.write(f"train_dir={args.train_dir}\n")
        f.write(f"dataset_json={args.dataset_json}\n")
        f.write(f"generic_manifest={args.generic_manifest}\n")
        f.write(f"formation_target_steps={args.formation_target_steps}\n")
        f.write(
            "selected_checkpoints="
            + ",".join(f"{spec.label}:{spec.step}" for spec in non_base_checkpoints)
            + "\n"
        )
        final_anchor_key = aggregation_meta["final_anchor_key"]
        f.write(f"reference_checkpoint={aggregation_meta['reference_checkpoint_label']}\n")
        f.write(f"final_anchor=L{final_anchor_key[0]}/P{final_anchor_key[1]}\n")
        f.write(f"num_checkpoints={len(non_base_checkpoints)}\n")
        f.write(summary_df.to_string(index=False))
        f.write("\n")

    print(f"Saved Experiment 12 outputs under {args.output_dir}")


if __name__ == "__main__":
    main()
