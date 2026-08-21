"""Experiment 13B orchestrator: method-aligned mitigation (B1 + B2).

Trains LoRA adapters on the medical (openmed) pure_domain manifest -- same
data Exp 13A used -- with three new methods:
    * mu_shift          (B1 only)
    * cf_kl             (B2 only)
    * mu_shift_cf_kl    (B1 + B2; the headline)
plus an optional lambda_mu sensitivity smoke on mu_shift_cf_kl.

For each finished checkpoint, runs Exp 1 (trace re-extraction) and Exp 11
(image-grounding sensitivity) via the existing eval plumbing. Pulls Exp 13A
baselines (pure_domain, generic_mixing_1:1) from results_vlm_exp13a_paper and
emits a side-by-side summary CSV.

Domain support
--------------
The current eval scaffold (run_vlm_experiment11_image_grounding.py and
vlm_exp9_eval_controlled.sh) only wires up ``medical`` and ``ocr_document``
controlled domains. AdaptLLM-released checkpoints for food / remote_sensing
exist but their *training data* is not in the canonical manifest format that
LocalCanonicalVLMDataset consumes, so a full 3-domain LoRA retrain is out of
scope for this run. This orchestrator therefore runs on ``medical`` only and
the summary CSV is keyed by (domain="medical", method).
"""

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

ROOT_DIR = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT_DIR / "scripts"
SRC_DIR = ROOT_DIR / "src"
for p in (SCRIPTS_DIR, SRC_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from run_vlm_experiment12_formation_dynamics import (  # noqa: E402
    CheckpointSpec,
    _extract_exp11_metrics,
    _find_method_dir,
    _run_exp1_for_checkpoint,
    _run_exp11_for_checkpoint,
)
from vlm_experiment_utils import load_vector_grid  # noqa: E402


DEFAULT_DOMAIN = "medical"
DEFAULT_TRAIN_MANIFEST = (
    ROOT_DIR
    / ".cache"
    / "exp9_exp10"
    / "matrices"
    / "medical"
    / "fixed_budget_mixing"
    / "pure_domain"
    / "train_manifest.json"
)
DEFAULT_DOMAIN_EVAL_MANIFEST = (
    ROOT_DIR
    / ".cache"
    / "exp9_exp10"
    / "matrices"
    / "medical"
    / "shared_eval"
    / "domain_eval_manifest.json"
)
DEFAULT_GENERIC_EVAL_MANIFEST = (
    ROOT_DIR
    / ".cache"
    / "exp9_exp10"
    / "matrices"
    / "medical"
    / "shared_eval"
    / "generic_eval_manifest.json"
)
DEFAULT_DIFFING_LAYERS = "[0.125,0.25,0.375,0.5,0.625,0.75,0.875,1.0]"
EXP13A_PAPER_DIR = ROOT_DIR / "results_vlm_exp13a_paper"


@dataclass(frozen=True)
class MethodSpec:
    name: str
    extra_train_args: tuple[str, ...]


def _make_method_specs(
    lambda_mu: float,
    lambda_kl: float,
    anchor_layer: int,
    anchor_n_positions: int,
) -> list[MethodSpec]:
    common = (
        "--anchor-layer", str(anchor_layer),
        "--anchor-n-positions", str(anchor_n_positions),
    )
    return [
        # === [FOOD_RS_EXT_PURE] add pure_domain spec ===
        MethodSpec(
            name="pure_domain",
            extra_train_args=(
                "--method", "pure_domain",
                "--lambda-mu", "0.0",
                "--lambda-kl", "0.0",
                *common,
            ),
        ),
        # === [/FOOD_RS_EXT_PURE] ===
        MethodSpec(
            name="mu_shift",
            extra_train_args=(
                "--method", "mu_shift",
                "--lambda-mu", str(lambda_mu),
                "--lambda-kl", "0.0",
                *common,
            ),
        ),
        MethodSpec(
            name="cf_kl",
            extra_train_args=(
                "--method", "cf_kl",
                "--lambda-mu", "0.0",
                "--lambda-kl", str(lambda_kl),
                *common,
            ),
        ),
        MethodSpec(
            name="mu_shift_cf_kl",
            extra_train_args=(
                "--method", "mu_shift_cf_kl",
                "--lambda-mu", str(lambda_mu),
                "--lambda-kl", str(lambda_kl),
                *common,
            ),
        ),
    ]


def _run_cmd(cmd: list[str], *, cwd: Path, env: dict[str, str] | None = None) -> None:
    print(f"[Exp13B] Running: {shlex.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=str(cwd), env=env, check=True)


def _train_complete(train_dir: Path) -> bool:
    return (
        (train_dir / "training_summary.json").exists()
        and (train_dir / "adapter_model.safetensors").exists()
    )


def _run_training(
    *,
    method: MethodSpec,
    train_manifest: Path,
    output_dir: Path,
    base_model_id: str,
    processor_id: str,
    max_train_steps: int,
    extra_args: list[str],
    overwrite: bool,
) -> None:
    if _train_complete(output_dir) and not overwrite:
        print(f"[Exp13B] Reusing {output_dir} ({method.name})", flush=True)
        return
    output_dir.mkdir(parents=True, exist_ok=True)
    python_bin = os.environ.get("PYTHON_BIN", sys.executable)
    cmd = [
        python_bin,
        str(SCRIPTS_DIR / "train_vlm_qwen_lora_method_aligned.py"),
        "--train-manifest", str(train_manifest),
        "--output-dir", str(output_dir),
        "--base-model-id", base_model_id,
        "--processor-id", processor_id,
        "--bf16",
        "--gradient-checkpointing",
        *method.extra_train_args,
        *extra_args,
    ]
    if max_train_steps and max_train_steps > 0:
        cmd += ["--max-train-steps", str(max_train_steps)]
    _run_cmd(cmd, cwd=ROOT_DIR)


def _trace_metrics(eval_dir: Path, anchor_layer: int, anchor_position: int) -> dict[str, Any]:
    try:
        method_dir = _find_method_dir(eval_dir / "exp1_results")
    except FileNotFoundError:
        return {
            "trace_anchor_diff_norm": float("nan"),
            "trace_anchor_normalized_diff_norm": float("nan"),
            "trace_best_normalized_diff_norm": float("nan"),
            "trace_best_layer": float("nan"),
            "trace_best_position": float("nan"),
        }
    grid = load_vector_grid(method_dir)
    if not grid:
        return {
            "trace_anchor_diff_norm": float("nan"),
            "trace_anchor_normalized_diff_norm": float("nan"),
            "trace_best_normalized_diff_norm": float("nan"),
            "trace_best_layer": float("nan"),
            "trace_best_position": float("nan"),
        }
    anchor_cell = grid.get((anchor_layer, anchor_position))
    best_key = max(grid, key=lambda k: float(grid[k]["normalized_diff_norm"]))
    return {
        "trace_anchor_diff_norm": float(anchor_cell["diff_norm"]) if anchor_cell else float("nan"),
        "trace_anchor_normalized_diff_norm": float(anchor_cell["normalized_diff_norm"]) if anchor_cell else float("nan"),
        "trace_best_normalized_diff_norm": float(grid[best_key]["normalized_diff_norm"]),
        "trace_best_layer": int(best_key[0]),
        "trace_best_position": int(best_key[1]),
    }


def _baseline_rows_from_exp13a(domain: str) -> list[dict[str, Any]]:
    """Pull pure_domain and 1:1 generic_mixing rows from Exp 13A summary CSVs."""
    out: list[dict[str, Any]] = []
    for tag, ratio_dir in [
        ("pure_domain", "summary_pure_domain"),
        ("generic_mixing_1_to_1", "summary_domain_plus_generic_1_to_1"),
    ]:
        csv = EXP13A_PAPER_DIR / ratio_dir / "experiment13_summary.csv"
        if not csv.exists():
            print(f"[Exp13B] WARN: baseline CSV missing {csv}", flush=True)
            continue
        df = pd.read_csv(csv)
        for _, row in df.iterrows():
            if str(row.get("domain", "")) != domain:
                continue
            out.append(
                {
                    "domain": domain,
                    "method": tag,
                    "train_dir": row.get("train_dir", ""),
                    "trace_best_normalized_diff_norm": float(row.get("trace_best_normalized_diff_norm", float("nan"))),
                    "trace_best_layer": row.get("trace_best_layer", float("nan")),
                    "trace_best_position": row.get("trace_best_position", float("nan")),
                    # Image-grounding gap (mean across cross + blank) -- exp13a column.
                    "generic_mean_sensitivity_gap": float(row.get("generic_mean_sensitivity_gap", float("nan"))),
                    "generic_blank_sensitivity_gap": float(row.get("generic_blank_sensitivity_gap", float("nan"))),
                    "generic_cross_sensitivity_gap": float(row.get("generic_cross_sensitivity_gap", float("nan"))),
                }
            )
            break
    return out


def _build_summary_row(
    *,
    domain: str,
    method: str,
    train_dir: Path,
    eval_dir: Path,
    anchor_layer: int,
    anchor_position: int,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "domain": domain,
        "method": method,
        "train_dir": str(train_dir),
        "eval_dir": str(eval_dir),
    }
    row.update(_trace_metrics(eval_dir, anchor_layer, anchor_position))

    exp11_dir = eval_dir / "exp11"
    if (exp11_dir / "experiment11_summary.csv").exists():
        try:
            row.update(_extract_exp11_metrics(exp11_dir, domain, "finetuned"))
        except Exception as exc:
            row["exp11_error"] = str(exc)
    else:
        row["exp11_error"] = "no exp11 summary"
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description="Exp 13B orchestrator")
    parser.add_argument("--domain", default=DEFAULT_DOMAIN,
                        choices=["medical", "food", "remote_sensing"],  # === [FOOD_RS_EXT] ===
                        help="Controlled domain. Wired: medical (Biomed), food, remote_sensing.")
    parser.add_argument("--methods", nargs="*", default=["pure_domain", "mu_shift", "cf_kl", "mu_shift_cf_kl"],
                        help="Subset of methods to run. Order matters for the summary.")
    parser.add_argument("--lambda-mu", type=float, default=1.0)
    parser.add_argument("--lambda-kl", type=float, default=0.5)
    parser.add_argument("--anchor-layer", type=int, default=21)
    parser.add_argument("--anchor-position", type=int, default=0)
    parser.add_argument("--anchor-n-positions", type=int, default=4)
    parser.add_argument("--steps", type=int, default=-1,
                        help="If >0, override num_train_epochs with this many max_steps (smoke test).")
    parser.add_argument("--train-manifest", type=Path, default=DEFAULT_TRAIN_MANIFEST)
    parser.add_argument("--domain-eval-manifest", type=Path, default=DEFAULT_DOMAIN_EVAL_MANIFEST)
    parser.add_argument("--generic-eval-manifest", type=Path, default=DEFAULT_GENERIC_EVAL_MANIFEST)
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="e.g. results_vlm_exp13b_paper")
    parser.add_argument("--base-model-id", default="Qwen/Qwen2.5-VL-3B-Instruct")
    parser.add_argument("--processor-id", default="Qwen/Qwen2.5-VL-3B-Instruct")
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--skip-exp1", action="store_true")
    parser.add_argument("--skip-exp11", action="store_true")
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
    parser.add_argument("--extra-train-args", type=str, default="",
                        help="Additional args passed through to the inner trainer (space-separated).")
    args = parser.parse_args()

    output_root = args.output_dir.expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    methods = _make_method_specs(
        lambda_mu=args.lambda_mu,
        lambda_kl=args.lambda_kl,
        anchor_layer=args.anchor_layer,
        anchor_n_positions=args.anchor_n_positions,
    )
    selected = [m for m in methods if m.name in args.methods]
    if not selected:
        raise SystemExit(f"No methods matched {args.methods}")

    extra_train_args = shlex.split(args.extra_train_args) if args.extra_train_args.strip() else []

    summary_rows: list[dict[str, Any]] = []

    for method in selected:
        domain_root = output_root / args.domain / method.name
        train_dir = domain_root / "train"
        eval_dir = domain_root / "eval"

        if not args.skip_train:
            _run_training(
                method=method,
                train_manifest=args.train_manifest,
                output_dir=train_dir,
                base_model_id=args.base_model_id,
                processor_id=args.processor_id,
                max_train_steps=args.steps,
                extra_args=extra_train_args,
                overwrite=args.overwrite,
            )

        checkpoint = CheckpointSpec(
            label="final",
            step=int(args.steps) if args.steps and args.steps > 0 else 0,
            path=train_dir,
            is_base=False,
        )

        if not args.skip_exp1:
            _run_exp1_for_checkpoint(
                domain=args.domain,
                dataset_json=args.domain_eval_manifest,
                checkpoint=checkpoint,
                output_root=eval_dir.parent,  # exp1 writes under eval_dir.parent / "final" / "exp1_results"
                diffing_max_samples=args.diffing_max_samples,
                diffing_n=args.diffing_n,
                diffing_layers=args.diffing_layers,
                overwrite=args.overwrite,
            )

        if not args.skip_exp11:
            _run_exp11_for_checkpoint(
                domain=args.domain,
                dataset_json=args.domain_eval_manifest,
                checkpoint=checkpoint,
                output_root=eval_dir.parent,
                generic_manifest=args.generic_eval_manifest,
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

        summary_rows.append(
            _build_summary_row(
                domain=args.domain,
                method=method.name,
                train_dir=train_dir,
                eval_dir=eval_dir.parent / "final",  # actual exp1/exp11 dir from helpers
                anchor_layer=args.anchor_layer,
                anchor_position=args.anchor_position,
            )
        )

    # Append Exp 13A baseline rows for comparison.
    baseline_rows = _baseline_rows_from_exp13a(args.domain)
    summary_rows = baseline_rows + summary_rows

    df = pd.DataFrame(summary_rows)
    summary_csv = output_root / "exp13b_summary.csv"
    df.to_csv(summary_csv, index=False)
    config_json = output_root / "exp13b_config.json"
    with config_json.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "domain": args.domain,
                "methods": args.methods,
                "lambda_mu": args.lambda_mu,
                "lambda_kl": args.lambda_kl,
                "anchor_layer": args.anchor_layer,
                "anchor_position": args.anchor_position,
                "anchor_n_positions": args.anchor_n_positions,
                "steps": args.steps,
                "train_manifest": str(args.train_manifest),
                "output_dir": str(output_root),
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
    print(f"[Exp13B] Wrote summary to {summary_csv}", flush=True)


if __name__ == "__main__":
    main()
