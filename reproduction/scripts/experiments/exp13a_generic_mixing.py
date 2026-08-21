from __future__ import annotations

import argparse
import json
import math
import os
import shlex
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT_DIR / "scripts"
SRC_DIR = ROOT_DIR / "src"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from run_vlm_experiment12_formation_dynamics import (  # noqa: E402
    CheckpointSpec,
    _extract_exp11_metrics,
    _find_method_dir,
    _run_exp1_for_checkpoint,
    _run_exp11_for_checkpoint,
    _to_serializable,
)
from vlm_experiment_utils import load_vector_grid  # noqa: E402


DEFAULT_GENERIC_MANIFEST = ROOT_DIR / ".cache" / "exp9_exp10" / "normalized" / "generic_visualwebinstruct.json"
DEFAULT_DIFFING_LAYERS = "[0.125,0.25,0.375,0.5,0.625,0.75,0.875,1.0]"
PRIMARY_CAUSAL_VARIANT = "remove_correct_delta"


def _resolve_repo_path(path_ref: str | Path) -> Path:
    candidate = Path(path_ref).expanduser()
    if candidate.is_absolute():
        return candidate.resolve()
    direct = candidate.resolve()
    if direct.exists():
        return direct
    return (ROOT_DIR / candidate).resolve()


def _run_command(cmd: list[str], *, cwd: Path, env: dict[str, str] | None = None) -> None:
    print(f"[Exp13] Running: {shlex.join(cmd)}")
    subprocess.run(cmd, cwd=str(cwd), env=env, check=True)


def _exp1_root_from_eval_dir(eval_dir: Path) -> Path:
    direct_candidates = (
        eval_dir / "exp1_results",
        eval_dir / "exp1",
    )
    for candidate in direct_candidates:
        if candidate.exists():
            return candidate
    nested_candidates: list[Path] = []
    for child in sorted(path for path in eval_dir.iterdir() if path.is_dir()):
        nested_candidates.extend(
            [
                child / "exp1_results",
                child / "exp1",
            ]
        )
    for candidate in nested_candidates:
        if candidate.exists():
            return candidate
    return eval_dir / "exp1_results"


def _exp11_dir_from_eval_dir(eval_dir: Path) -> Path:
    direct = eval_dir / "exp11"
    if direct.exists():
        return direct
    for child in sorted(path for path in eval_dir.iterdir() if path.is_dir()):
        candidate = child / "exp11"
        if candidate.exists():
            return candidate
    return direct


def _train_complete(train_dir: Path) -> bool:
    return (train_dir / "training_summary.json").exists() and (train_dir / "adapter_model.safetensors").exists()


def _exp6_complete(output_dir: Path) -> bool:
    return (
        (output_dir / "experiment6_final_summary.csv").exists()
        and (output_dir / "experiment6_final_tradeoff.csv").exists()
    )


def _maybe_float(value: Any) -> float:
    if value is None:
        return float("nan")
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def _is_close(a: float, b: float) -> bool:
    return math.isclose(float(a), float(b), rel_tol=0.0, abs_tol=1e-9)


def _format_ratio_label(value: float) -> str:
    if _is_close(value, 0.0):
        return "0"
    return f"{value:g}"


@dataclass(frozen=True)
class MixJob:
    domain: str
    experiment_group: str
    ratio_name: str
    ratio_value: float
    domain_count: int
    generic_count: int
    train_count: int
    sweep_size: int
    size_label: str
    summary_path: Path
    train_manifest: Path
    domain_eval_manifest: Path
    generic_eval_manifest: Path
    probe_generic_manifest: Path
    train_dir: Path
    eval_dir: Path

    @property
    def ratio_display(self) -> str:
        return _format_ratio_label(self.ratio_value)


def _load_jobs(
    *,
    matrix_index: Path,
    train_output_root: Path,
    eval_output_root: Path,
    group_filter: str,
    size_filter: int,
    ratio_filter: set[str] | None,
) -> list[MixJob]:
    jobs = json.loads(matrix_index.read_text(encoding="utf-8"))
    out: list[MixJob] = []
    for payload in jobs:
        if str(payload.get("experiment_group", "")) != group_filter:
            continue
        sweep_size = int(payload.get("sweep_size", payload.get("domain_count", -1)))
        if sweep_size != int(size_filter):
            continue
        ratio_name = str(payload["ratio_name"])
        if ratio_filter and ratio_name not in ratio_filter:
            continue

        train_manifest = _resolve_repo_path(str(payload["train_manifest"]))
        summary_path = train_manifest.parent / "summary.json"
        domain = str(payload["domain"])
        domain_count = int(payload["domain_count"])
        ratio_value = float(payload["ratio_value"])
        generic_count = int(payload["generic_count"])
        train_count = int(payload["train_count"])
        size_label = str(payload.get("size_label", f"size_{sweep_size}"))
        eval_size_dir = size_label
        train_dir = train_output_root / group_filter / ratio_name / eval_size_dir
        eval_dir = eval_output_root / group_filter / ratio_name / eval_size_dir

        out.append(
            MixJob(
                domain=domain,
                experiment_group=group_filter,
                ratio_name=ratio_name,
                ratio_value=ratio_value,
                domain_count=domain_count,
                generic_count=generic_count,
                train_count=train_count,
                sweep_size=sweep_size,
                size_label=size_label,
                summary_path=summary_path,
                train_manifest=train_manifest,
                domain_eval_manifest=_resolve_repo_path(str(payload["domain_eval_manifest"])),
                generic_eval_manifest=_resolve_repo_path(str(payload["generic_eval_manifest"])),
                probe_generic_manifest=_resolve_repo_path(str(payload["probe_generic_manifest"])),
                train_dir=train_dir,
                eval_dir=eval_dir,
            )
        )
    return sorted(out, key=lambda job: (job.ratio_value, job.ratio_name))


def _resolve_adapter_dir(train_dir: Path, *, prefer: str) -> Path:
    checkpoints = sorted(
        [path for path in train_dir.glob("checkpoint-*") if path.is_dir()],
        key=lambda path: int(path.name.split("-")[-1]) if path.name.split("-")[-1].isdigit() else -1,
    )
    if prefer == "latest" and checkpoints:
        return checkpoints[-1]
    return train_dir


def _run_training_for_job(
    *,
    job: MixJob,
    overwrite: bool,
    train_extra_args: list[str],
) -> None:
    if _train_complete(job.train_dir) and not overwrite:
        print(f"[Exp13] Reusing existing training outputs for {job.ratio_name}")
        return

    job.train_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        "bash",
        str(ROOT_DIR / "run" / "vlm_exp9_train_qwen.sh"),
        str(job.summary_path),
        str(job.train_dir),
        *train_extra_args,
    ]
    _run_command(cmd, cwd=ROOT_DIR)


def _run_exp6_for_job(
    *,
    job: MixJob,
    adapter_dir: Path,
    output_dir: Path,
    domain_eval_samples: int,
    generic_eval_samples: int,
    generic_generation_batch_size: int,
    max_generic_input_tokens: int,
    alphas: str,
    overwrite: bool,
) -> None:
    if _exp6_complete(output_dir) and not overwrite:
        print(f"[Exp13] Reusing existing Exp 6 final outputs for {job.ratio_name}")
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    if job.domain == "medical":
        env["CONTROLLED_MEDICAL_LOCAL_JSON_PATH"] = str(job.domain_eval_manifest)
        env["CONTROLLED_MEDICAL_ADAPTER_ID"] = str(adapter_dir)
    elif job.domain == "ocr_document":
        env["CONTROLLED_OCR_DOCUMENT_LOCAL_JSON_PATH"] = str(job.domain_eval_manifest)
        env["CONTROLLED_OCR_DOCUMENT_ADAPTER_ID"] = str(adapter_dir)
    else:
        raise ValueError(f"Unsupported controlled domain: {job.domain}")

    python_bin = os.environ.get("PYTHON_BIN", sys.executable)
    cmd = [
        python_bin,
        str(ROOT_DIR / "scripts" / "run_vlm_experiment6_causal_final.py"),
        "--results-root",
        str(_exp1_root_from_eval_dir(job.eval_dir)),
        "--output-dir",
        str(output_dir),
        "--domains",
        job.domain,
        "--generic-manifest",
        str(job.generic_eval_manifest),
        "--domain-eval-samples",
        str(domain_eval_samples),
        "--generic-eval-samples",
        str(generic_eval_samples),
        "--generic-generation-batch-size",
        str(generic_generation_batch_size),
        "--max-generic-input-tokens",
        str(max_generic_input_tokens),
        "--alphas",
        alphas,
    ]
    _run_command(cmd, cwd=ROOT_DIR, env=env)

    plot_cmd = [
        python_bin,
        str(ROOT_DIR / "scripts" / "plot_vlm_experiment6_final.py"),
        "--summary-csv",
        str(output_dir / "experiment6_final_summary.csv"),
        "--gap-csv",
        str(output_dir / "experiment6_final_gap.csv"),
        "--tradeoff-csv",
        str(output_dir / "experiment6_final_tradeoff.csv"),
        "--output-dir",
        str(job.eval_dir / "exp6_final_plots"),
    ]
    _run_command(plot_cmd, cwd=ROOT_DIR, env=env)


def _trace_metrics_from_eval_dir(eval_dir: Path) -> dict[str, Any]:
    method_dir = _find_method_dir(_exp1_root_from_eval_dir(eval_dir))
    grid = load_vector_grid(method_dir)
    if not grid:
        raise ValueError(f"Empty trace grid under {method_dir}")
    best_key = max(grid, key=lambda key: float(grid[key]["normalized_diff_norm"]))
    best_payload = grid[best_key]
    mean_norm = sum(float(payload["normalized_diff_norm"]) for payload in grid.values()) / len(grid)
    return {
        "trace_best_normalized_diff_norm": float(best_payload["normalized_diff_norm"]),
        "trace_mean_normalized_diff_norm": float(mean_norm),
        "trace_best_layer": int(best_key[0]),
        "trace_best_position": int(best_key[1]),
        "trace_num_cells": len(grid),
    }


def _pick_alpha_row(df: pd.DataFrame, *, target_alpha: float) -> pd.Series:
    if df.empty:
        raise ValueError("Cannot pick alpha row from an empty DataFrame")
    mask = df["alpha"].astype(float).apply(lambda value: _is_close(value, target_alpha))
    if mask.any():
        return df[mask].iloc[0]
    idx = (df["alpha"].astype(float) - float(target_alpha)).abs().idxmin()
    return df.loc[idx]


def _exp6_metrics_from_dir(exp6_dir: Path) -> dict[str, Any]:
    tradeoff_csv = exp6_dir / "experiment6_final_tradeoff.csv"
    gap_csv = exp6_dir / "experiment6_final_gap.csv"
    if not tradeoff_csv.exists() or not gap_csv.exists():
        return {
            "exp6_anchor_layer": float("nan"),
            "exp6_anchor_position": float("nan"),
            "exp6_best_alpha": float("nan"),
            "exp6_best_domain_cost": float("nan"),
            "exp6_best_generic_recovery": float("nan"),
            "exp6_best_net_recovery_minus_cost": float("nan"),
            "exp6_best_domain_minus_generic": float("nan"),
            "exp6_alpha1_domain_cost": float("nan"),
            "exp6_alpha1_generic_recovery": float("nan"),
            "exp6_alpha1_net_recovery_minus_cost": float("nan"),
            "exp6_alpha1_domain_minus_generic": float("nan"),
        }

    tradeoff_df = pd.read_csv(tradeoff_csv)
    gap_df = pd.read_csv(gap_csv)
    primary_tradeoff_df = tradeoff_df[tradeoff_df["variant"] == PRIMARY_CAUSAL_VARIANT].copy()
    primary_gap_df = gap_df[gap_df["variant"] == PRIMARY_CAUSAL_VARIANT].copy()
    if primary_tradeoff_df.empty or primary_gap_df.empty:
        return {
            "exp6_anchor_layer": float("nan"),
            "exp6_anchor_position": float("nan"),
            "exp6_best_alpha": float("nan"),
            "exp6_best_domain_cost": float("nan"),
            "exp6_best_generic_recovery": float("nan"),
            "exp6_best_net_recovery_minus_cost": float("nan"),
            "exp6_best_domain_minus_generic": float("nan"),
            "exp6_alpha1_domain_cost": float("nan"),
            "exp6_alpha1_generic_recovery": float("nan"),
            "exp6_alpha1_net_recovery_minus_cost": float("nan"),
            "exp6_alpha1_domain_minus_generic": float("nan"),
        }

    best_tradeoff_row = primary_tradeoff_df.loc[primary_tradeoff_df["net_recovery_minus_cost"].idxmax()]
    alpha1_tradeoff_row = _pick_alpha_row(primary_tradeoff_df, target_alpha=1.0)
    alpha1_gap_row = _pick_alpha_row(primary_gap_df, target_alpha=float(alpha1_tradeoff_row["alpha"]))

    best_gap_matches = primary_gap_df[
        primary_gap_df["alpha"].astype(float).apply(lambda value: _is_close(value, float(best_tradeoff_row["alpha"])))
    ]
    best_gap_row = best_gap_matches.iloc[0] if not best_gap_matches.empty else alpha1_gap_row

    return {
        "exp6_anchor_layer": int(best_tradeoff_row["anchor_layer"]),
        "exp6_anchor_position": int(best_tradeoff_row["anchor_position"]),
        "exp6_best_alpha": float(best_tradeoff_row["alpha"]),
        "exp6_best_domain_cost": float(best_tradeoff_row["domain_cost"]),
        "exp6_best_generic_recovery": float(best_tradeoff_row["generic_recovery"]),
        "exp6_best_net_recovery_minus_cost": float(best_tradeoff_row["net_recovery_minus_cost"]),
        "exp6_best_domain_minus_generic": float(best_gap_row["domain_minus_generic"]),
        "exp6_alpha1_domain_cost": float(alpha1_tradeoff_row["domain_cost"]),
        "exp6_alpha1_generic_recovery": float(alpha1_tradeoff_row["generic_recovery"]),
        "exp6_alpha1_net_recovery_minus_cost": float(alpha1_tradeoff_row["net_recovery_minus_cost"]),
        "exp6_alpha1_domain_minus_generic": float(alpha1_gap_row["domain_minus_generic"]),
    }


def _training_metrics_from_dir(train_dir: Path) -> dict[str, Any]:
    summary_path = train_dir / "training_summary.json"
    if not summary_path.exists():
        return {}
    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    return {
        "train_base_model_id": str(payload.get("base_model_id", "")),
        "train_processor_id": str(payload.get("processor_id", "")),
        "train_manifest": str(payload.get("train_manifest", "")),
        "train_num_samples": _maybe_float(payload.get("num_train_samples")),
        "train_seed": _maybe_float(payload.get("seed")),
        "train_num_epochs": _maybe_float(payload.get("num_train_epochs")),
        "train_learning_rate": _maybe_float(payload.get("learning_rate")),
        "train_lora_rank": _maybe_float(payload.get("lora_rank")),
        "train_lora_alpha": _maybe_float(payload.get("lora_alpha")),
        "train_lora_dropout": _maybe_float(payload.get("lora_dropout")),
    }


def _default_exp11_metrics() -> dict[str, float]:
    keys = [
        "domain_correct_nll",
        "generic_correct_nll",
        "generic_cross_delta_nll",
        "generic_blank_delta_nll",
        "domain_cross_delta_nll",
        "generic_cross_sensitivity_base",
        "generic_cross_sensitivity_finetuned",
        "generic_blank_sensitivity_base",
        "generic_blank_sensitivity_finetuned",
        "domain_cross_sensitivity_base",
        "domain_cross_sensitivity_finetuned",
        "generic_cross_sensitivity_gap",
        "generic_blank_sensitivity_gap",
        "domain_cross_sensitivity_gap",
        "generic_mean_sensitivity_base",
        "generic_mean_sensitivity_finetuned",
        "generic_mean_sensitivity_gap",
        "cross_source_score",
        "blank_source_score",
        "cross_source_score_gap_vs_base",
        "blank_source_score_gap_vs_base",
        "cross_pred_matches_source",
        "blank_pred_matches_source",
        "cross_pred_matches_source_gap_vs_base",
        "blank_pred_matches_source_gap_vs_base",
    ]
    return {key: float("nan") for key in keys}


def _default_trace_metrics() -> dict[str, float]:
    return {
        "trace_best_normalized_diff_norm": float("nan"),
        "trace_mean_normalized_diff_norm": float("nan"),
        "trace_best_layer": float("nan"),
        "trace_best_position": float("nan"),
        "trace_num_cells": float("nan"),
    }


def _build_summary_row(job: MixJob) -> dict[str, Any]:
    row: dict[str, Any] = {
        "domain": job.domain,
        "experiment_group": job.experiment_group,
        "ratio_name": job.ratio_name,
        "ratio_value": float(job.ratio_value),
        "ratio_display": job.ratio_display,
        "size_label": job.size_label,
        "sweep_size": int(job.sweep_size),
        "domain_count": int(job.domain_count),
        "generic_count": int(job.generic_count),
        "train_count": int(job.train_count),
        "generic_fraction_vs_domain": float(job.generic_count) / float(job.domain_count) if job.domain_count else float("nan"),
        "generic_fraction_of_train": float(job.generic_count) / float(job.train_count) if job.train_count else float("nan"),
        "summary_path": str(job.summary_path),
        "train_dir": str(job.train_dir),
        "eval_dir": str(job.eval_dir),
        "domain_eval_manifest": str(job.domain_eval_manifest),
        "generic_eval_manifest": str(job.generic_eval_manifest),
    }
    row.update(_training_metrics_from_dir(job.train_dir))
    row.update(_default_trace_metrics())
    row.update(_default_exp11_metrics())

    try:
        row.update(_trace_metrics_from_eval_dir(job.eval_dir))
    except Exception as exc:
        row["trace_error"] = str(exc)

    exp11_dir = _exp11_dir_from_eval_dir(job.eval_dir)
    if (exp11_dir / "experiment11_summary.csv").exists():
        try:
            row.update(_extract_exp11_metrics(exp11_dir, job.domain, "finetuned"))
        except Exception as exc:
            row["exp11_error"] = str(exc)

    try:
        row.update(_exp6_metrics_from_dir(job.eval_dir / "exp6_final"))
    except Exception as exc:
        row["exp6_error"] = str(exc)
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 13: mitigation by generic mixing")
    parser.add_argument("--matrix-index", type=Path, required=True)
    parser.add_argument("--train-output-root", type=Path, required=True)
    parser.add_argument("--eval-output-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--group-filter", type=str, default="fixed_budget_mixing")
    parser.add_argument("--size-filter", type=int, default=20000)
    parser.add_argument("--ratio-filter", nargs="*", default=None)
    parser.add_argument("--adapter-preference", choices=["root", "latest"], default="root")
    parser.add_argument("--train-extra-args", type=str, default="")
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--skip-exp1", action="store_true")
    parser.add_argument("--skip-exp11", action="store_true")
    parser.add_argument("--skip-exp6", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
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
    parser.add_argument("--exp6-alphas", type=str, default="0.0,0.2,0.4,0.6,0.8,1.0,1.2")
    args = parser.parse_args()

    args.matrix_index = args.matrix_index.expanduser().resolve()
    args.train_output_root = args.train_output_root.expanduser().resolve()
    args.eval_output_root = args.eval_output_root.expanduser().resolve()
    args.output_dir = args.output_dir.expanduser().resolve()
    ratio_filter = set(args.ratio_filter) if args.ratio_filter else None

    jobs = _load_jobs(
        matrix_index=args.matrix_index,
        train_output_root=args.train_output_root,
        eval_output_root=args.eval_output_root,
        group_filter=args.group_filter,
        size_filter=args.size_filter,
        ratio_filter=ratio_filter,
    )
    if not jobs:
        raise FileNotFoundError(
            f"No jobs matched group={args.group_filter} size={args.size_filter} under {args.matrix_index}"
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    train_extra_args = shlex.split(args.train_extra_args)

    for job in jobs:
        print()
        print("========================================")
        print(f"[Exp13] ratio={job.ratio_name} value={job.ratio_value:g}")
        print("========================================")

        if not args.skip_train:
            _run_training_for_job(
                job=job,
                overwrite=args.overwrite,
                train_extra_args=train_extra_args,
            )

        adapter_dir = _resolve_adapter_dir(job.train_dir, prefer=args.adapter_preference)
        checkpoint = CheckpointSpec(
            label=job.size_label,
            step=int(round(job.ratio_value * 1000)),
            path=adapter_dir,
            is_base=False,
        )

        if not args.skip_exp1:
            _run_exp1_for_checkpoint(
                domain=job.domain,
                dataset_json=job.domain_eval_manifest,
                checkpoint=checkpoint,
                output_root=job.eval_dir.parent,
                diffing_max_samples=args.diffing_max_samples,
                diffing_n=args.diffing_n,
                diffing_layers=args.diffing_layers,
                overwrite=args.overwrite,
            )

        if not args.skip_exp11:
            _run_exp11_for_checkpoint(
                domain=job.domain,
                dataset_json=job.domain_eval_manifest,
                checkpoint=checkpoint,
                output_root=job.eval_dir.parent,
                generic_manifest=job.generic_eval_manifest,
                conditions=["correct_image", "cross_domain_counterfactual_image", "blank_image"],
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

        if not args.skip_exp6:
            _run_exp6_for_job(
                job=job,
                adapter_dir=adapter_dir,
                output_dir=job.eval_dir / "exp6_final",
                domain_eval_samples=args.domain_eval_samples,
                generic_eval_samples=args.generic_eval_samples,
                generic_generation_batch_size=args.generic_generation_batch_size,
                max_generic_input_tokens=args.max_input_tokens,
                alphas=args.exp6_alphas,
                overwrite=args.overwrite,
            )

    summary_rows = [_build_summary_row(job) for job in jobs]
    summary_df = pd.DataFrame(summary_rows).sort_values(["ratio_value", "ratio_name"]).reset_index(drop=True)
    summary_csv = args.output_dir / "experiment13_summary.csv"
    summary_df.to_csv(summary_csv, index=False)

    config_payload = {
        "matrix_index": args.matrix_index,
        "train_output_root": args.train_output_root,
        "eval_output_root": args.eval_output_root,
        "output_dir": args.output_dir,
        "group_filter": args.group_filter,
        "size_filter": args.size_filter,
        "ratio_filter": args.ratio_filter,
        "adapter_preference": args.adapter_preference,
        "train_extra_args": train_extra_args,
        "skip_train": args.skip_train,
        "skip_exp1": args.skip_exp1,
        "skip_exp11": args.skip_exp11,
        "skip_exp6": args.skip_exp6,
        "overwrite": args.overwrite,
        "jobs": summary_rows,
    }
    with (args.output_dir / "experiment13_config.json").open("w", encoding="utf-8") as f:
        json.dump(_to_serializable(config_payload), f, indent=2, ensure_ascii=False)

    with (args.output_dir / "experiment13_summary.txt").open("w", encoding="utf-8") as f:
        f.write("Experiment 13: mitigation by generic mixing\n")
        f.write(f"matrix_index={args.matrix_index}\n")
        f.write(f"group_filter={args.group_filter}\n")
        f.write(f"size_filter={args.size_filter}\n")
        f.write(summary_df.to_string(index=False))
        f.write("\n")

    print()
    print(f"Saved Experiment 13 summary to {summary_csv}")


if __name__ == "__main__":
    main()
