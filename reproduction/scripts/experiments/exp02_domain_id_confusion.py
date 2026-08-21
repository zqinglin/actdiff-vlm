from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import torch

from vlm_experiment_utils import (
    DEFAULT_DOMAINS,
    cosine_similarity,
    discover_seed_dirs,
    load_vector_grid,
)


def _predict_with_centroids(
    train_vectors: dict[str, list[torch.Tensor]],
    target_vec: torch.Tensor,
) -> tuple[str, dict[str, float]]:
    centroids: dict[str, torch.Tensor] = {
        domain: torch.stack(vectors, dim=0).mean(dim=0)
        for domain, vectors in train_vectors.items()
        if vectors
    }
    scores = {domain: cosine_similarity(target_vec, centroid) for domain, centroid in centroids.items()}
    pred = max(scores.items(), key=lambda kv: kv[1])[0]
    return pred, scores


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 2: cross-domain readout for VLM ADL")
    parser.add_argument("--results-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-name", type=str, default="qwen25_VL_3B_Instruct")
    parser.add_argument("--domains", nargs="*", default=DEFAULT_DOMAINS)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    seed_dirs = discover_seed_dirs(args.results_root)
    if len(seed_dirs) < 2:
        raise ValueError(
            f"Need at least 2 seed_* directories under {args.results_root} to run Experiment 2, got {seed_dirs}"
        )

    vectors_by_seed_domain: dict[str, dict[str, dict[tuple[int, int], torch.Tensor]]] = {}
    all_cells: set[tuple[int, int]] = set()
    for seed_name, seed_dir in seed_dirs:
        per_domain: dict[str, dict[tuple[int, int], torch.Tensor]] = {}
        for domain in args.domains:
            method_dir = seed_dir / args.model_name / domain / "vlm_activation_difference_lens"
            if not method_dir.exists():
                raise FileNotFoundError(f"Missing method dir for {seed_name}/{domain}: {method_dir}")
            grid = load_vector_grid(method_dir)
            per_domain[domain] = {cell: payload["diff_vec"] for cell, payload in grid.items()}
            all_cells.update(grid.keys())
        vectors_by_seed_domain[seed_name] = per_domain

    cell_rows: list[dict] = []
    ensemble_rows: list[dict] = []
    confusion_counts: dict[tuple[int, int], Counter] = defaultdict(Counter)
    ensemble_confusion: Counter = Counter()

    for seed_name, _seed_dir in seed_dirs:
        train_seed_names = [name for name, _ in seed_dirs if name != seed_name]
        for layer, position in sorted(all_cells):
            for gold_domain in args.domains:
                target_vec = vectors_by_seed_domain[seed_name][gold_domain][(layer, position)]
                train_vectors: dict[str, list[torch.Tensor]] = defaultdict(list)
                for train_seed in train_seed_names:
                    for domain in args.domains:
                        train_vectors[domain].append(
                            vectors_by_seed_domain[train_seed][domain][(layer, position)]
                        )
                pred_domain, scores = _predict_with_centroids(train_vectors, target_vec)
                correct = int(pred_domain == gold_domain)
                cell_rows.append(
                    {
                        "seed": seed_name,
                        "domain": gold_domain,
                        "layer": layer,
                        "position": position,
                        "pred_domain": pred_domain,
                        "correct": correct,
                        **{f"score_{domain}": score for domain, score in scores.items()},
                    }
                )
                confusion_counts[(layer, position)][(gold_domain, pred_domain)] += 1

        for gold_domain in args.domains:
            score_sums: dict[str, float] = {domain: 0.0 for domain in args.domains}
            n_cells = 0
            for layer, position in sorted(all_cells):
                target_vec = vectors_by_seed_domain[seed_name][gold_domain][(layer, position)]
                train_vectors = defaultdict(list)
                for train_seed in train_seed_names:
                    for domain in args.domains:
                        train_vectors[domain].append(
                            vectors_by_seed_domain[train_seed][domain][(layer, position)]
                        )
                _pred_domain, scores = _predict_with_centroids(train_vectors, target_vec)
                for domain, score in scores.items():
                    score_sums[domain] += score
                n_cells += 1
            avg_scores = {domain: score / max(n_cells, 1) for domain, score in score_sums.items()}
            pred_domain = max(avg_scores.items(), key=lambda kv: kv[1])[0]
            ensemble_rows.append(
                {
                    "seed": seed_name,
                    "domain": gold_domain,
                    "pred_domain": pred_domain,
                    "correct": int(pred_domain == gold_domain),
                    **{f"score_{domain}": score for domain, score in avg_scores.items()},
                }
            )
            ensemble_confusion[(gold_domain, pred_domain)] += 1

    cell_df = pd.DataFrame(cell_rows).sort_values(["layer", "position", "seed", "domain"])
    ensemble_df = pd.DataFrame(ensemble_rows).sort_values(["seed", "domain"])
    cell_df.to_csv(args.output_dir / "experiment2_cell_predictions.csv", index=False)
    ensemble_df.to_csv(args.output_dir / "experiment2_ensemble_predictions.csv", index=False)

    acc_df = (
        cell_df.groupby(["layer", "position"], as_index=False)["correct"]
        .mean()
        .rename(columns={"correct": "accuracy"})
    )
    acc_df.to_csv(args.output_dir / "experiment2_accuracy_by_cell.csv", index=False)

    pivot = acc_df.pivot(index="layer", columns="position", values="accuracy").sort_index()
    plt.figure(figsize=(8, 6))
    ax = sns.heatmap(pivot, annot=True, fmt=".2f", cmap="viridis", vmin=0.0, vmax=1.0)
    ax.set_title("Experiment 2: leave-one-seed-out domain accuracy")
    ax.set_xlabel("Assistant Response Position")
    ax.set_ylabel("Layer")
    plt.tight_layout()
    plt.savefig(args.output_dir / "experiment2_accuracy_heatmap.png", dpi=220)
    plt.close()

    best_row = acc_df.sort_values(["accuracy", "layer", "position"], ascending=[False, True, True]).iloc[0]
    best_layer = int(best_row["layer"])
    best_position = int(best_row["position"])

    best_confusion = pd.DataFrame(
        0,
        index=args.domains,
        columns=args.domains,
        dtype=int,
    )
    for (gold, pred), count in confusion_counts[(best_layer, best_position)].items():
        best_confusion.loc[gold, pred] = count
    plt.figure(figsize=(7, 6))
    ax = sns.heatmap(best_confusion, annot=True, fmt="d", cmap="Blues")
    ax.set_title(f"Experiment 2: confusion at best cell (layer={best_layer}, pos={best_position})")
    ax.set_xlabel("Predicted Domain")
    ax.set_ylabel("Gold Domain")
    plt.tight_layout()
    plt.savefig(args.output_dir / "experiment2_best_cell_confusion.png", dpi=220)
    plt.close()
    best_confusion.to_csv(args.output_dir / "experiment2_best_cell_confusion.csv")

    ensemble_confusion_df = pd.DataFrame(0, index=args.domains, columns=args.domains, dtype=int)
    for (gold, pred), count in ensemble_confusion.items():
        ensemble_confusion_df.loc[gold, pred] = count
    plt.figure(figsize=(7, 6))
    ax = sns.heatmap(ensemble_confusion_df, annot=True, fmt="d", cmap="Greens")
    ax.set_title("Experiment 2: confusion for all-cell ensemble readout")
    ax.set_xlabel("Predicted Domain")
    ax.set_ylabel("Gold Domain")
    plt.tight_layout()
    plt.savefig(args.output_dir / "experiment2_ensemble_confusion.png", dpi=220)
    plt.close()
    ensemble_confusion_df.to_csv(args.output_dir / "experiment2_ensemble_confusion.csv")

    summary_lines = [
        f"num_seeds={len(seed_dirs)}",
        f"best_cell_layer={best_layer}",
        f"best_cell_position={best_position}",
        f"best_cell_accuracy={float(best_row['accuracy']):.4f}",
        f"ensemble_accuracy={float(ensemble_df['correct'].mean()):.4f}",
    ]
    with open(args.output_dir / "experiment2_summary.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(summary_lines) + "\n")

    print(f"Saved Experiment 2 outputs under {args.output_dir}")
    print("\n".join(summary_lines))


if __name__ == "__main__":
    main()
