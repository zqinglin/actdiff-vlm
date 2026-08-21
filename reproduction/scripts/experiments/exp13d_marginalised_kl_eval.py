"""Exp 13D evaluator: runs exp1 (trace) + exp11 (image-grounding) on the
two new method dirs ``mu_shift_cf_kl_multi`` and ``cf_kl_sameCF`` produced
by the modified trainer, then appends two rows to exp13b_summary.csv.

Reuses helpers from run_vlm_experiment13b_method_aligned and
run_vlm_experiment12_formation_dynamics.

Run from repo root, vlmttt env (peft + transformers needed for both exp1
trace extraction and exp11 image-grounding).
"""

from __future__ import annotations

import argparse
import sys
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


METHODS = [
    {
        "name": "mu_shift_cf_kl_multi",
        "train_dir": ROOT_DIR / "results_vlm_exp13b_paper/medical/mu_shift_cf_kl_multi/train",
        "eval_root": ROOT_DIR / "results_vlm_exp13b_paper/medical/mu_shift_cf_kl_multi/eval",
    },
    {
        "name": "cf_kl_sameCF",
        "train_dir": ROOT_DIR / "results_vlm_exp13b_paper/medical/cf_kl_sameCF/train",
        "eval_root": ROOT_DIR / "results_vlm_exp13b_paper/medical/cf_kl_sameCF/eval",
    },
]

DOMAIN = "medical"
DOMAIN_EVAL_MANIFEST = (
    ROOT_DIR / ".cache/exp9_exp10/matrices/medical/shared_eval/domain_eval_manifest.json"
)
GENERIC_EVAL_MANIFEST = (
    ROOT_DIR / ".cache/exp9_exp10/matrices/medical/shared_eval/generic_eval_manifest.json"
)
DEFAULT_DIFFING_LAYERS = "[0.125,0.25,0.375,0.5,0.625,0.75,0.875,1.0]"
ANCHOR_LAYER = 21
ANCHOR_POS = 0


def _trace_metrics(eval_dir: Path) -> dict[str, Any]:
    out = {
        "trace_anchor_diff_norm": float("nan"),
        "trace_anchor_normalized_diff_norm": float("nan"),
        "trace_best_normalized_diff_norm": float("nan"),
        "trace_best_layer": float("nan"),
        "trace_best_position": float("nan"),
    }
    try:
        method_dir = _find_method_dir(eval_dir / "exp1_results")
    except FileNotFoundError:
        return out
    grid = load_vector_grid(method_dir)
    if not grid:
        return out
    anchor = grid.get((ANCHOR_LAYER, ANCHOR_POS))
    best_key = max(grid, key=lambda k: float(grid[k]["normalized_diff_norm"]))
    return {
        "trace_anchor_diff_norm": float(anchor["diff_norm"]) if anchor else float("nan"),
        "trace_anchor_normalized_diff_norm": float(anchor["normalized_diff_norm"]) if anchor else float("nan"),
        "trace_best_normalized_diff_norm": float(grid[best_key]["normalized_diff_norm"]),
        "trace_best_layer": int(best_key[0]),
        "trace_best_position": int(best_key[1]),
    }


def _row_for(method_name: str, train_dir: Path, eval_dir_final: Path) -> dict[str, Any]:
    row: dict[str, Any] = {
        "domain": DOMAIN,
        "method": method_name,
        "method_root": str(train_dir.parent),
    }
    row.update(_trace_metrics(eval_dir_final))
    exp11_dir = eval_dir_final / "exp11"
    if (exp11_dir / "experiment11_summary.csv").exists():
        try:
            row.update(_extract_exp11_metrics(exp11_dir, DOMAIN, "finetuned"))
        except Exception as exc:
            row["exp11_error"] = str(exc)
    else:
        row["exp11_error"] = "no exp11 summary"
    return row


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-exp1", action="store_true")
    parser.add_argument("--skip-exp11", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--diffing-max-samples", type=int, default=512)
    parser.add_argument("--diffing-n", type=int, default=8)
    parser.add_argument("--domain-eval-samples", type=int, default=64)
    parser.add_argument("--generic-eval-samples", type=int, default=64)
    parser.add_argument("--generation-samples", type=int, default=32)
    parser.add_argument("--generation-max-new-tokens", type=int, default=96)
    parser.add_argument("--generic-target-max-new-tokens", type=int, default=80)
    parser.add_argument("--generic-generation-batch-size", type=int, default=8)
    parser.add_argument("--max-input-tokens", type=int, default=2048)
    args = parser.parse_args()

    rows: list[dict[str, Any]] = []
    for spec in METHODS:
        train_dir = spec["train_dir"]
        eval_root = spec["eval_root"]
        eval_final = eval_root / "final"
        print(f"[Exp13D-eval] === Method {spec['name']} ===", flush=True)
        if not (train_dir / "adapter_model.safetensors").exists():
            print(f"[Exp13D-eval] SKIP {spec['name']}: training not complete at {train_dir}")
            continue
        checkpoint = CheckpointSpec(
            label="final",
            step=0,
            path=train_dir,
            is_base=False,
        )
        if not args.skip_exp1:
            _run_exp1_for_checkpoint(
                domain=DOMAIN,
                dataset_json=DOMAIN_EVAL_MANIFEST,
                checkpoint=checkpoint,
                output_root=eval_root,
                diffing_max_samples=args.diffing_max_samples,
                diffing_n=args.diffing_n,
                diffing_layers=DEFAULT_DIFFING_LAYERS,
                overwrite=args.overwrite,
            )
        if not args.skip_exp11:
            _run_exp11_for_checkpoint(
                domain=DOMAIN,
                dataset_json=DOMAIN_EVAL_MANIFEST,
                checkpoint=checkpoint,
                output_root=eval_root,
                generic_manifest=GENERIC_EVAL_MANIFEST,
                conditions=["correct_image", "cross_domain_counterfactual_image", "blank_image"],
                domain_eval_samples=args.domain_eval_samples,
                generic_eval_samples=args.generic_eval_samples,
                generation_samples=args.generation_samples,
                generic_target_max_new_tokens=args.generic_target_max_new_tokens,
                generic_generation_batch_size=args.generic_generation_batch_size,
                generation_max_new_tokens=args.generation_max_new_tokens,
                max_input_tokens=args.max_input_tokens,
                seed=0,
                overwrite=args.overwrite,
            )
        rows.append(_row_for(spec["name"], train_dir, eval_final))

    summary_csv = ROOT_DIR / "results_vlm_exp13b_paper" / "exp13b_summary.csv"
    if summary_csv.exists():
        existing = pd.read_csv(summary_csv)
        # Keep only rows that are not our new ones; we'll re-append below.
        existing = existing[~existing["method"].isin([s["name"] for s in METHODS])]
        df = pd.concat([existing] + [pd.DataFrame([r]) for r in rows], ignore_index=True)
    else:
        df = pd.DataFrame(rows)
    df.to_csv(summary_csv, index=False)
    print(f"[Exp13D-eval] Wrote {summary_csv} with {len(df)} rows")


if __name__ == "__main__":
    main()
