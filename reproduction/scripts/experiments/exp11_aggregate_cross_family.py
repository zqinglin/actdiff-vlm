"""
Aggregate the 18-cell cross-family Exp11 probe outputs into:
  - results_vlm_exp11_cross_family/aggregate/cross_family_summary.csv
    (per family x domain x condition x eval_group: mean_base_delta, mean_ft_delta,
     mean_sensitivity_gap with std across 3 seeds)
  - docs/EMNLP-paper/paper/figures/fig_app_cross_family_exp11.png
    (grouped bar chart: x=condition, hue=family, panel=domain, value=base-ft gap)

Also compares against the published Qwen2.5-VL-3B paper baseline (mean across the
3 paper seeds of results_vlm_exp11_paper/seed_*/experiment11_sensitivity_gap.csv).

Usage:
  python scripts/aggregate_crossfam_probe.py \
    --root .
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


FAMILIES = ["llama32_11B_Vision_Instruct", "llava_next_llama3_8B"]
DOMAINS = ["adaptllm_biomed", "adaptllm_food", "adaptllm_remote_sensing"]
SEEDS = [0, 1, 2]
CONDITIONS = [
    "correct_image",
    "blank_image",
    "gaussian_noise",
    "same_domain_counterfactual_image",
    "cross_domain_counterfactual_image",
]
FAMILY_LABEL = {
    "llama32_11B_Vision_Instruct": "Llama-3.2-V-11B",
    "llava_next_llama3_8B": "LLaVA-NeXT-Llama3-8B",
    "qwen25_VL_3B_Instruct": "Qwen2.5-VL-3B (paper)",
}
DOMAIN_LABEL = {
    "adaptllm_biomed": "biomed",
    "adaptllm_food": "food",
    "adaptllm_remote_sensing": "remote sensing",
}
CONDITION_LABEL = {
    "correct_image": "correct",
    "blank_image": "blank",
    "gaussian_noise": "gauss",
    "same_domain_counterfactual_image": "same-CF",
    "cross_domain_counterfactual_image": "cross-CF",
}


def _collect_probe_rows(root: Path) -> pd.DataFrame:
    rows = []
    for family in FAMILIES:
        for domain in DOMAINS:
            for seed in SEEDS:
                path = (
                    root / "results_vlm_exp11_cross_family" / family / domain
                    / f"seed_{seed}" / "probe_summary.csv"
                )
                if not path.exists():
                    print(f"WARN missing {path}", file=sys.stderr)
                    continue
                df = pd.read_csv(path)
                df["family"] = family
                df["seed"] = seed
                rows.append(df)
    if not rows:
        raise SystemExit("No probe_summary.csv found.")
    return pd.concat(rows, ignore_index=True)


def _collect_qwen_paper_rows(root: Path) -> pd.DataFrame:
    rows = []
    for seed in SEEDS:
        path = (
            root / "results_vlm_exp11_paper" / f"seed_{seed}"
            / "experiment11_sensitivity_gap.csv"
        )
        if not path.exists():
            continue
        df = pd.read_csv(path)
        df["family"] = "qwen25_VL_3B_Instruct"
        df["seed"] = seed
        rows.append(df)
    if not rows:
        return pd.DataFrame()
    return pd.concat(rows, ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    root = args.root

    summary_df = _collect_probe_rows(root)
    # Per (family, source_domain, eval_group, model_variant, condition) ->
    # aggregate across seeds (mean of mean_delta_nll_vs_correct, std).
    agg = (
        summary_df.groupby(
            ["family", "source_domain", "eval_group", "model_variant", "condition"]
        )["mean_delta_nll_vs_correct"]
        .agg(["mean", "std", "count"])
        .reset_index()
        .rename(
            columns={
                "mean": "mean_delta_nll_vs_correct",
                "std": "std_delta_nll_vs_correct",
            }
        )
    )

    # Now build sensitivity-gap: base - finetuned (per family, domain, eval_group, condition).
    pivot = agg.pivot_table(
        index=["family", "source_domain", "eval_group", "condition"],
        columns="model_variant",
        values="mean_delta_nll_vs_correct",
    ).reset_index()
    pivot["base_minus_finetuned_sensitivity"] = pivot.get("base", 0.0) - pivot.get(
        "finetuned", 0.0
    )

    # Also compute the same gap PER SEED so we can get std across seeds for the gap.
    per_seed_pivot = (
        summary_df.pivot_table(
            index=["family", "source_domain", "eval_group", "condition", "seed"],
            columns="model_variant",
            values="mean_delta_nll_vs_correct",
        )
        .reset_index()
    )
    per_seed_pivot["gap"] = per_seed_pivot.get("base", 0.0) - per_seed_pivot.get(
        "finetuned", 0.0
    )
    gap_stats = (
        per_seed_pivot.groupby(["family", "source_domain", "eval_group", "condition"])[
            "gap"
        ]
        .agg(["mean", "std", "count"])
        .reset_index()
        .rename(columns={"mean": "gap_mean", "std": "gap_std", "count": "n_seeds"})
    )

    out_dir = root / "results_vlm_exp11_cross_family" / "aggregate"
    out_dir.mkdir(parents=True, exist_ok=True)

    agg.to_csv(out_dir / "per_variant_delta_nll.csv", index=False)
    gap_stats.to_csv(out_dir / "sensitivity_gap_stats.csv", index=False)
    per_seed_pivot.to_csv(out_dir / "sensitivity_gap_per_seed.csv", index=False)

    # Append Qwen paper baseline (mean over paper seeds).
    qwen_df = _collect_qwen_paper_rows(root)
    if not qwen_df.empty:
        qwen_agg = (
            qwen_df.groupby(["source_domain", "eval_group", "condition"])[
                "base_minus_finetuned_sensitivity"
            ]
            .agg(["mean", "std", "count"])
            .reset_index()
            .rename(columns={"mean": "gap_mean", "std": "gap_std", "count": "n_seeds"})
        )
        qwen_agg["family"] = "qwen25_VL_3B_Instruct"
        qwen_agg = qwen_agg[
            ["family", "source_domain", "eval_group", "condition", "gap_mean", "gap_std", "n_seeds"]
        ]
        combined = pd.concat([gap_stats, qwen_agg], ignore_index=True)
    else:
        combined = gap_stats
    combined.to_csv(out_dir / "sensitivity_gap_stats_with_qwen_baseline.csv", index=False)

    # ---- Figure ----
    # Layout: 1 row x 3 domain columns. Each panel shows generic_eval gaps (largest signal)
    # for the 4 non-correct conditions, with 3 family bars per condition.
    fig, axes = plt.subplots(
        1, len(DOMAINS), figsize=(13, 4.0), sharey=True
    )
    families_in_plot = FAMILIES + ["qwen25_VL_3B_Instruct"]
    bar_colors = {
        "llama32_11B_Vision_Instruct": "#d95f02",
        "llava_next_llama3_8B": "#7570b3",
        "qwen25_VL_3B_Instruct": "#1b9e77",
    }
    plot_conditions = [c for c in CONDITIONS if c != "correct_image"]
    bar_width = 0.25
    x = np.arange(len(plot_conditions))

    for ax, domain in zip(axes, DOMAINS):
        for j, fam in enumerate(families_in_plot):
            means = []
            stds = []
            for c in plot_conditions:
                sub = combined[
                    (combined["family"] == fam)
                    & (combined["source_domain"] == domain)
                    & (combined["eval_group"] == "generic_eval")
                    & (combined["condition"] == c)
                ]
                if sub.empty:
                    means.append(np.nan)
                    stds.append(0.0)
                else:
                    means.append(float(sub["gap_mean"].iloc[0]))
                    sd = sub["gap_std"].iloc[0]
                    stds.append(float(sd) if pd.notna(sd) else 0.0)
            offset = (j - (len(families_in_plot) - 1) / 2) * bar_width
            ax.bar(
                x + offset,
                means,
                bar_width,
                yerr=stds,
                label=FAMILY_LABEL[fam],
                color=bar_colors[fam],
                capsize=2,
                edgecolor="black",
                linewidth=0.5,
            )
        ax.axhline(0.0, color="gray", lw=0.6)
        ax.set_xticks(x)
        ax.set_xticklabels([CONDITION_LABEL[c] for c in plot_conditions], rotation=20)
        ax.set_title(DOMAIN_LABEL[domain])
        ax.set_ylabel("base − FT sensitivity gap\n(generic-eval Δ NLL nats)")
        ax.grid(axis="y", alpha=0.3)
    axes[0].legend(loc="upper left", fontsize=8, framealpha=0.9)
    fig.suptitle("Cross-Family Behavioral Recurrence of Image-Grounding Collapse", y=1.02)
    fig.tight_layout()

    fig_dir = root / "docs" / "EMNLP-paper" / "paper" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    png_path = fig_dir / "fig_app_cross_family_exp11.png"
    pdf_path = fig_dir / "fig_app_cross_family_exp11.pdf"
    fig.savefig(png_path, dpi=200, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)

    # ---- Text summary ----
    with open(out_dir / "summary.txt", "w", encoding="utf-8") as f:
        f.write("Cross-family Exp11 NLL probe aggregate summary\n")
        f.write(f"families={FAMILIES}\n")
        f.write(f"domains={DOMAINS}\n")
        f.write(f"seeds={SEEDS}\n\n")
        f.write("--- generic_eval base-FT sensitivity gap (mean over seeds) ---\n")
        pivot_g = combined[combined["eval_group"] == "generic_eval"].pivot_table(
            index=["source_domain", "condition"],
            columns="family",
            values="gap_mean",
        )
        f.write(pivot_g.to_string(float_format=lambda v: f"{v:+.3f}"))
        f.write("\n\n--- domain_eval base-FT sensitivity gap ---\n")
        pivot_d = combined[combined["eval_group"] == "domain_eval"].pivot_table(
            index=["source_domain", "condition"],
            columns="family",
            values="gap_mean",
        )
        f.write(pivot_d.to_string(float_format=lambda v: f"{v:+.3f}"))
        f.write("\n")

    print(f"Wrote {out_dir / 'sensitivity_gap_stats.csv'}")
    print(f"Wrote {out_dir / 'sensitivity_gap_stats_with_qwen_baseline.csv'}")
    print(f"Wrote {png_path}")
    print(f"Wrote {pdf_path}")
    print(f"Wrote {out_dir / 'summary.txt'}")


if __name__ == "__main__":
    main()
