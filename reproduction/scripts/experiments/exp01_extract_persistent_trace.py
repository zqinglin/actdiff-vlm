from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import torch
from matplotlib.colors import LinearSegmentedColormap


DOMAIN_LABELS = {
    "adaptllm_remote_sensing": "Remote Sensing",
    "adaptllm_food": "Food",
    "adaptllm_biomed": "Biomed",
}
PAPER_HEATMAP_CMAP = LinearSegmentedColormap.from_list(
    "paper_blue_green_gray",
    ["#F5F7F6", "#DCE8E3", "#BED7CF", "#8EB7AE", "#5F8F88"],
)


def _pretty_domain_label(domain: str) -> str:
    return DOMAIN_LABELS.get(domain, domain.replace("_", " ").title())


def _sorted_layer_dirs(method_dir: Path) -> list[Path]:
    return sorted(
        (p for p in method_dir.iterdir() if p.is_dir() and p.name.startswith("layer_")),
        key=lambda p: int(p.name.split("_")[1]),
    )


def _single_dataset_dir(layer_dir: Path) -> Path:
    dataset_dirs = [p for p in layer_dir.iterdir() if p.is_dir()]
    if len(dataset_dirs) != 1:
        raise ValueError(f"Expected exactly one dataset directory under {layer_dir}, got {dataset_dirs}")
    return dataset_dirs[0]


def _collect_domain_rows(domain: str, method_dir: Path) -> list[dict]:
    rows: list[dict] = []
    for layer_dir in _sorted_layer_dirs(method_dir):
        layer = int(layer_dir.name.split("_")[1])
        dataset_dir = _single_dataset_dir(layer_dir)
        mean_paths = sorted(dataset_dir.glob("mean_pos_*.pt"), key=lambda p: int(p.stem.split("_")[-1]))
        for mean_path in mean_paths:
            position = int(mean_path.stem.split("_")[-1])
            base_path = dataset_dir / f"base_mean_pos_{position}.pt"
            ft_path = dataset_dir / f"ft_mean_pos_{position}.pt"
            diff_vec = torch.load(mean_path, map_location="cpu")
            base_vec = torch.load(base_path, map_location="cpu")
            ft_vec = torch.load(ft_path, map_location="cpu")

            diff_norm = float(torch.norm(diff_vec))
            base_norm = float(torch.norm(base_vec))
            ft_norm = float(torch.norm(ft_vec))
            avg_norm = (base_norm + ft_norm) / 2.0
            normalized_diff_norm = diff_norm / avg_norm if avg_norm > 0 else 0.0

            rows.append(
                {
                    "domain": domain,
                    "dataset": dataset_dir.name,
                    "layer": layer,
                    "position": position,
                    "diff_norm": diff_norm,
                    "base_norm": base_norm,
                    "ft_norm": ft_norm,
                    "normalized_diff_norm": normalized_diff_norm,
                }
            )
    return rows


def _plot_heatmap(df: pd.DataFrame, title: str, out_path: Path, metric: str) -> None:
    pivot = df.pivot(index="layer", columns="position", values=metric).sort_index()
    plt.figure(figsize=(8, 6))
    ax = sns.heatmap(
        pivot,
        annot=True,
        fmt=".2f",
        cmap=PAPER_HEATMAP_CMAP,
        linewidths=0.4,
        linecolor="#F3F5F4",
        cbar_kws={"shrink": 0.88},
    )
    ax.set_title(title)
    ax.set_xlabel("Assistant Response Position")
    ax.set_ylabel("Layer")
    plt.tight_layout()
    plt.savefig(out_path, dpi=220)
    plt.close()


def _plot_combined_heatmaps(df: pd.DataFrame, out_path: Path, metric: str) -> None:
    domains = list(dict.fromkeys(df["domain"].tolist()))
    fig, axes = plt.subplots(2, 2, figsize=(14, 11))
    axes = axes.flatten()

    for idx, domain in enumerate(domains):
        ax = axes[idx]
        pivot = (
            df[df["domain"] == domain]
            .pivot(index="layer", columns="position", values=metric)
            .sort_index()
        )
        sns.heatmap(
            pivot,
            annot=True,
            fmt=".2f",
            cmap=PAPER_HEATMAP_CMAP,
            ax=ax,
            cbar=idx == 0,
            linewidths=0.4,
            linecolor="#F3F5F4",
            cbar_kws={"shrink": 0.88} if idx == 0 else None,
        )
        ax.set_title(_pretty_domain_label(domain))
        ax.set_xlabel("Assistant Response Position")
        ax.set_ylabel("Layer")

    avg_df = (
        df.groupby(["layer", "position"], as_index=False)[metric]
        .mean()
        .assign(domain="average")
    )
    avg_pivot = avg_df.pivot(index="layer", columns="position", values=metric).sort_index()
    ax = axes[3]
    sns.heatmap(
        avg_pivot,
        annot=True,
        fmt=".2f",
        cmap=PAPER_HEATMAP_CMAP,
        ax=ax,
        cbar=False,
        linewidths=0.4,
        linecolor="#F3F5F4",
    )
    ax.set_title("Average")
    ax.set_xlabel("Assistant Response Position")
    ax.set_ylabel("Layer")

    plt.tight_layout()
    plt.savefig(out_path, dpi=220)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 1: existence and layer profile for VLM ADL")
    parser.add_argument("--results-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--domains",
        nargs="*",
        default=["adaptllm_remote_sensing", "adaptllm_food", "adaptllm_biomed"],
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    all_rows: list[dict] = []
    available_domains: list[str] = []
    for domain in args.domains:
        method_dir = args.results_root / domain / "vlm_activation_difference_lens"
        if not method_dir.exists():
            print(f"Skipping missing domain: {domain} ({method_dir})")
            continue
        available_domains.append(domain)
        all_rows.extend(_collect_domain_rows(domain, method_dir))

    if not all_rows:
        raise FileNotFoundError(
            f"No available VLM ADL results found under {args.results_root} for requested domains {args.domains}"
        )

    df = pd.DataFrame(all_rows).sort_values(["domain", "layer", "position"]).reset_index(drop=True)
    csv_path = args.output_dir / "experiment1_metrics.csv"
    df.to_csv(csv_path, index=False)

    for domain in available_domains:
        domain_df = df[df["domain"] == domain]
        _plot_heatmap(
            domain_df,
            title=f"{_pretty_domain_label(domain)}: Normalized Diff Norm",
            out_path=args.output_dir / f"{domain}_normalized_diff_heatmap.png",
            metric="normalized_diff_norm",
        )

    _plot_combined_heatmaps(
        df[df["domain"].isin(available_domains)],
        out_path=args.output_dir / "experiment1_combined_normalized_diff_heatmaps.png",
        metric="normalized_diff_norm",
    )

    layer_profile = (
        df.groupby(["domain", "layer"], as_index=False)["normalized_diff_norm"]
        .mean()
        .rename(columns={"normalized_diff_norm": "avg_normalized_diff_norm"})
    )
    layer_profile.to_csv(args.output_dir / "experiment1_layer_profile.csv", index=False)

    position_profile = (
        df.groupby(["domain", "position"], as_index=False)["normalized_diff_norm"]
        .mean()
        .rename(columns={"normalized_diff_norm": "avg_normalized_diff_norm"})
    )
    position_profile.to_csv(args.output_dir / "experiment1_position_profile.csv", index=False)

    print(f"Saved metrics to {csv_path}")
    print(f"Saved plots under {args.output_dir}")


if __name__ == "__main__":
    main()
