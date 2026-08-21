from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import torch
from transformers import AutoTokenizer

from vlm_experiment_utils import (
    DEFAULT_DOMAINS,
    DOMAIN_KEYWORDS,
    cosine_similarity,
    load_vector_grid,
    token_matches_keywords,
)


CONDITION_ORDER = ["correct", "shuffled_image", "text_only", "blank_image", "gaussian_noise"]
CONDITION_LABELS = {
    "correct": "Correct Image + Text",
    "shuffled_image": "Shuffled Image + Text",
    "text_only": "Text-only",
    "blank_image": "Blank Image",
    "gaussian_noise": "Gaussian Noise",
}
DOMAIN_LABELS = {
    "adaptllm_remote_sensing": "Remote Sensing",
    "adaptllm_food": "Food",
    "adaptllm_biomed": "Biomed",
}
CONDITION_PALETTE = {
    "correct": "#BFD8E6",
    "shuffled_image": "#D7E1DE",
    "text_only": "#C8DDD5",
    "blank_image": "#A9CFC0",
    "gaussian_noise": "#8FC1B5",
}
DOMAIN_PALETTE = {
    "adaptllm_remote_sensing": "#6E95A8",
    "adaptllm_food": "#7AA79A",
    "adaptllm_biomed": "#8EA3A0",
}
PAPER_POINT_COLOR = "#587E78"
PAPER_LINE_COLOR = "#6B8F88"


def _pretty_domain_label(domain: str) -> str:
    return DOMAIN_LABELS.get(domain, domain.replace("_", " ").title())


def _decode_tokens(tokenizer, token_ids: torch.Tensor) -> list[str]:
    return [tokenizer.decode([int(tok_id)]) for tok_id in token_ids.tolist()]


def _load_positive_hit_rate(tokenizer, ll_path: Path, domain: str, top_k: int) -> float | None:
    if not ll_path.exists():
        return None
    top_p, top_i, _inv_top_p, _inv_top_i = torch.load(ll_path, map_location="cpu")
    k = min(top_k, int(top_i.shape[0]))
    tokens = _decode_tokens(tokenizer, top_i[:k])
    keywords = DOMAIN_KEYWORDS[domain]
    hits = sum(token_matches_keywords(token, keywords) for token in tokens)
    return hits / max(k, 1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 3: multimodal dependence controls")
    parser.add_argument("--results-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--processor-id", type=str, required=True)
    parser.add_argument("--model-name", type=str, default="qwen25_VL_3B_Instruct")
    parser.add_argument("--domains", nargs="*", default=DEFAULT_DOMAINS)
    parser.add_argument("--conditions", nargs="*", default=CONDITION_ORDER)
    parser.add_argument("--top-k", type=int, default=20)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(
        style="whitegrid",
        context="paper",
        rc={
            "axes.edgecolor": "#B8C6C2",
            "grid.color": "#E7EEEB",
            "grid.linewidth": 0.8,
            "axes.labelcolor": "#364240",
            "xtick.color": "#4C5A58",
            "ytick.color": "#4C5A58",
        },
    )
    tokenizer = AutoTokenizer.from_pretrained(args.processor_id, trust_remote_code=True)

    grids: dict[str, dict[str, dict[tuple[int, int], dict[str, object]]]] = {}
    all_cells: set[tuple[int, int]] = set()
    for condition in args.conditions:
        per_domain = {}
        for domain in args.domains:
            method_dir = args.results_root / condition / args.model_name / domain / "vlm_activation_difference_lens"
            if not method_dir.exists():
                raise FileNotFoundError(f"Missing results for condition={condition}, domain={domain}: {method_dir}")
            grid = load_vector_grid(method_dir)
            per_domain[domain] = grid
            all_cells.update(grid.keys())
        grids[condition] = per_domain

    correct_centroids = {
        domain: {
            cell: grids["correct"][domain][cell]["diff_vec"]
            for cell in all_cells
        }
        for domain in args.domains
    }

    cell_rows: list[dict] = []
    summary_rows: list[dict] = []
    for condition in args.conditions:
        per_domain_correctness: list[int] = []
        per_domain_norms: list[float] = []
        per_domain_hit_rates: list[float] = []
        for domain in args.domains:
            domain_cell_correctness: list[int] = []
            domain_cell_norms: list[float] = []
            domain_cell_hit_rates: list[float] = []
            for layer, position in sorted(all_cells):
                payload = grids[condition][domain][(layer, position)]
                vec = payload["diff_vec"]
                scores = {
                    candidate: cosine_similarity(vec, correct_centroids[candidate][(layer, position)])
                    for candidate in args.domains
                }
                pred_domain = max(scores.items(), key=lambda kv: kv[1])[0]
                correct = int(pred_domain == domain)
                positive_hit_rate = _load_positive_hit_rate(
                    tokenizer,
                    payload["logit_lens_path"],
                    domain,
                    args.top_k,
                )
                row = {
                    "condition": condition,
                    "condition_label": CONDITION_LABELS.get(condition, condition),
                    "domain": domain,
                    "domain_label": _pretty_domain_label(domain),
                    "layer": layer,
                    "position": position,
                    "normalized_diff_norm": float(payload["normalized_diff_norm"]),
                    "pred_domain": pred_domain,
                    "correct": correct,
                    "positive_hit_rate": positive_hit_rate,
                }
                row.update({f"score_{candidate}": score for candidate, score in scores.items()})
                cell_rows.append(row)
                domain_cell_correctness.append(correct)
                domain_cell_norms.append(float(payload["normalized_diff_norm"]))
                if positive_hit_rate is not None:
                    domain_cell_hit_rates.append(positive_hit_rate)
            summary_rows.append(
                {
                    "condition": condition,
                    "condition_label": CONDITION_LABELS.get(condition, condition),
                    "domain": domain,
                    "domain_label": _pretty_domain_label(domain),
                    "avg_normalized_diff_norm": sum(domain_cell_norms) / max(len(domain_cell_norms), 1),
                    "domain_readout_accuracy": sum(domain_cell_correctness) / max(len(domain_cell_correctness), 1),
                    "avg_positive_hit_rate": (
                        sum(domain_cell_hit_rates) / len(domain_cell_hit_rates)
                        if domain_cell_hit_rates
                        else None
                    ),
                }
            )
            per_domain_correctness.extend(domain_cell_correctness)
            per_domain_norms.extend(domain_cell_norms)
            per_domain_hit_rates.extend(domain_cell_hit_rates)
        summary_rows.append(
            {
                "condition": condition,
                "condition_label": CONDITION_LABELS.get(condition, condition),
                "domain": "__average__",
                "domain_label": "Average",
                "avg_normalized_diff_norm": sum(per_domain_norms) / max(len(per_domain_norms), 1),
                "domain_readout_accuracy": sum(per_domain_correctness) / max(len(per_domain_correctness), 1),
                "avg_positive_hit_rate": (
                    sum(per_domain_hit_rates) / len(per_domain_hit_rates)
                    if per_domain_hit_rates
                    else None
                ),
            }
        )

    cell_df = pd.DataFrame(cell_rows)
    summary_df = pd.DataFrame(summary_rows)
    cell_df.to_csv(args.output_dir / "experiment3_multimodal_cells.csv", index=False)
    summary_df.to_csv(args.output_dir / "experiment3_multimodal_summary.csv", index=False)

    avg_df = summary_df[summary_df["domain"] == "__average__"].copy()
    avg_df["condition"] = pd.Categorical(avg_df["condition"], categories=CONDITION_ORDER, ordered=True)
    avg_df = avg_df.sort_values("condition")

    for metric, ylabel, filename in (
        ("avg_normalized_diff_norm", "Average Normalized Diff Norm", "experiment3_multimodal_norm.png"),
        ("domain_readout_accuracy", "Domain Readout Accuracy", "experiment3_multimodal_accuracy.png"),
        ("avg_positive_hit_rate", "Average +Diff Lexical Hit Rate", "experiment3_multimodal_hit_rate.png"),
    ):
        plt.figure(figsize=(8, 5))
        sns.barplot(
            data=avg_df,
            x="condition_label",
            y=metric,
            hue="condition_label",
            order=[CONDITION_LABELS[c] for c in CONDITION_ORDER],
            palette=[CONDITION_PALETTE[c] for c in CONDITION_ORDER],
            legend=False,
        )
        plt.xticks(rotation=20, ha="right")
        plt.ylabel(ylabel)
        plt.xlabel("")
        plt.title(f"Experiment 3: {ylabel} across multimodal input conditions")
        plt.tight_layout()
        plt.savefig(args.output_dir / filename, dpi=220)
        plt.close()

    per_domain_df = summary_df[summary_df["domain"] != "__average__"].copy()
    per_domain_df["condition"] = pd.Categorical(per_domain_df["condition"], categories=CONDITION_ORDER, ordered=True)
    per_domain_df = per_domain_df.sort_values(["domain", "condition"])

    cell_plot_df = cell_df.copy()
    cell_plot_df["condition"] = pd.Categorical(cell_plot_df["condition"], categories=CONDITION_ORDER, ordered=True)
    cell_plot_df = cell_plot_df.sort_values(["domain", "condition", "layer", "position"])

    g = sns.catplot(
        data=cell_plot_df,
        x="condition_label",
        y="normalized_diff_norm",
        hue="condition_label",
        col="domain_label",
        order=[CONDITION_LABELS[c] for c in CONDITION_ORDER],
        kind="violin",
        inner=None,
        cut=0,
        sharey=True,
        height=4.2,
        aspect=0.95,
        palette=[CONDITION_PALETTE[c] for c in CONDITION_ORDER],
        saturation=1.0,
        legend=False,
    )
    for ax, domain in zip(g.axes.flat, args.domains):
        domain_points = cell_plot_df[cell_plot_df["domain"] == domain]
        sns.stripplot(
            data=domain_points,
            x="condition_label",
            y="normalized_diff_norm",
            order=[CONDITION_LABELS[c] for c in CONDITION_ORDER],
            ax=ax,
            color=PAPER_POINT_COLOR,
            alpha=0.42,
            size=2.3,
            jitter=0.22,
        )
        ax.tick_params(axis="x", rotation=20)
        ax.set_facecolor("#FBFCFB")
    g.set_axis_labels("", "Normalized Diff Norm")
    g.set_titles("{col_name}")
    g.tight_layout()
    g.savefig(args.output_dir / "experiment3_multimodal_norm_distribution.png", dpi=220)
    plt.close(g.figure)

    plt.figure(figsize=(9, 5))
    sns.lineplot(
        data=per_domain_df,
        x="condition_label",
        y="avg_normalized_diff_norm",
        hue="domain",
        palette=DOMAIN_PALETTE,
        marker="o",
        linewidth=2.0,
    )
    plt.xticks(rotation=20, ha="right")
    plt.ylabel("Average Normalized Diff Norm")
    plt.xlabel("")
    plt.title("Experiment 3: trace strength per domain under multimodal controls")
    plt.tight_layout()
    plt.savefig(args.output_dir / "experiment3_multimodal_per_domain_norm.png", dpi=220)
    plt.close()

    best_correct = (
        cell_df[cell_df["condition"] == "correct"]
        .groupby(["layer", "position"], as_index=False)["correct"]
        .mean()
        .sort_values(["correct", "layer", "position"], ascending=[False, True, True])
        .iloc[0]
    )
    best_layer = int(best_correct["layer"])
    best_position = int(best_correct["position"])
    compare_df = cell_df[
        (cell_df["layer"] == best_layer) & (cell_df["position"] == best_position)
    ].copy()
    compare_df["condition"] = pd.Categorical(compare_df["condition"], categories=CONDITION_ORDER, ordered=True)
    compare_df = compare_df.sort_values(["domain", "condition"])

    plt.figure(figsize=(9, 5))
    sns.barplot(
        data=compare_df,
        x="condition_label",
        y="correct",
        hue="domain",
        palette=DOMAIN_PALETTE,
        order=[CONDITION_LABELS[c] for c in CONDITION_ORDER],
    )
    plt.xticks(rotation=20, ha="right")
    plt.ylabel("Cell-level Domain Accuracy")
    plt.xlabel("")
    plt.title(f"Experiment 3: best-cell accuracy by condition (layer={best_layer}, pos={best_position})")
    plt.tight_layout()
    plt.savefig(args.output_dir / "experiment3_multimodal_best_cell_accuracy.png", dpi=220)
    plt.close()

    summary_lines = [
        f"best_correct_cell_layer={best_layer}",
        f"best_correct_cell_position={best_position}",
    ]
    for row in avg_df.itertuples(index=False):
        summary_lines.append(
            f"{row.condition}: norm={row.avg_normalized_diff_norm:.4f}, "
            f"accuracy={row.domain_readout_accuracy:.4f}, "
            f"hit_rate={(float(row.avg_positive_hit_rate) if pd.notna(row.avg_positive_hit_rate) else float('nan')):.4f}"
        )
    with open(args.output_dir / "experiment3_multimodal_summary.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(summary_lines) + "\n")

    print(f"Saved Experiment 3 multimodal outputs under {args.output_dir}")
    print("\n".join(summary_lines))


if __name__ == "__main__":
    main()
