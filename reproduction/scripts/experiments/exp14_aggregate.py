"""Step 5: Aggregate Exp14 cross-family results into summary CSV + figure.

Reads:
  - results_vlm_exp6_multilayer/remove_correct_delta/experiment6_ml_accuracy.csv (Qwen ref)
  - results_vlm_exp14_crossfam_causal/llava_next_llama3_8B/biomed/experiment14_ml_accuracy.csv
  - results_vlm_exp14_crossfam_causal/llama32_11B_Vision_Instruct/biomed/experiment14_ml_accuracy.csv

Writes:
  - results_vlm_exp14_crossfam_causal/cross_family_recovery_summary.csv
  - docs/EMNLP-paper/paper/figures/fig_app_cross_family_recovery.{png,pdf}
"""
import sys
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import csv

ROOT_DIR = Path(__file__).resolve().parents[1]

# ------------ Load data ---------------------------------------------------

# Qwen reference (Exp6 multilayer, matched trace arm)
qwen_path = ROOT_DIR / "results_vlm_exp6_multilayer" / "remove_correct_delta" / "experiment6_ml_accuracy.csv"
qwen_df = pd.read_csv(qwen_path)
qwen_overall = qwen_df[qwen_df["metric"] == "Overall"][["alpha", "value"]].copy()
qwen_base_overall = 0.550  # from Qwen Exp6 base evaluation (existing result)

# LLaVA-Next Exp14
llava_path = ROOT_DIR / "results_vlm_exp14_crossfam_causal" / "llava_next_llama3_8B" / "biomed" / "experiment14_ml_accuracy.csv"
llava_df = pd.read_csv(llava_path)
llava_overall = llava_df[(llava_df["metric"] == "Overall") & (llava_df["variant"] == "matched_trace")][["alpha", "value"]].copy()
llava_base_row = llava_df[(llava_df["metric"] == "Overall") & (llava_df["variant"] == "base")]
llava_base_acc = float(llava_base_row["value"].iloc[0]) if len(llava_base_row) > 0 else float("nan")

# Mllama Exp14
mllama_path = ROOT_DIR / "results_vlm_exp14_crossfam_causal" / "llama32_11B_Vision_Instruct" / "biomed" / "experiment14_ml_accuracy.csv"
mllama_df = pd.read_csv(mllama_path)
mllama_overall = mllama_df[(mllama_df["metric"] == "Overall") & (mllama_df["variant"] == "matched_trace")][["alpha", "value"]].copy()
mllama_base_row = mllama_df[(mllama_df["metric"] == "Overall") & (mllama_df["variant"] == "base")]
mllama_base_acc = float(mllama_base_row["value"].iloc[0]) if len(mllama_base_row) > 0 else float("nan")

print(f"Qwen base: {qwen_base_overall}")
print(f"LLaVA-Next base: {llava_base_acc:.4f}")
print(f"Mllama base: {mllama_base_acc:.4f}")
print("\nQwen overall by alpha:")
print(qwen_overall.to_string(index=False))
print("\nLLaVA-Next overall by alpha:")
print(llava_overall.to_string(index=False))
print("\nMllama overall by alpha:")
print(mllama_overall.to_string(index=False))

# ------------ Compute recovery metrics -----------------------------------
def recovery_metrics(base_acc, alphas_values_df, label):
    ft0 = alphas_values_df[alphas_values_df["alpha"] == 0.0]["value"].iloc[0]
    peak_row = alphas_values_df.loc[alphas_values_df["value"].idxmax()]
    peak_acc = peak_row["value"]
    peak_alpha = peak_row["alpha"]
    gap = base_acc - ft0
    recovery_pp = peak_acc - ft0
    recovery_pct = (recovery_pp / gap * 100) if gap > 1e-6 else float("nan")
    print(f"\n{label}:")
    print(f"  base={base_acc:.4f}, FT(a=0)={ft0:.4f}, gap={gap:.4f}")
    print(f"  peak={peak_acc:.4f} @ a={peak_alpha}, recovery={recovery_pp:+.4f} ({recovery_pct:+.1f}% of gap)")
    return dict(
        family=label,
        base_mmstar=round(base_acc, 4),
        ft_alpha0=round(ft0, 4),
        peak_acc=round(peak_acc, 4),
        peak_alpha=round(float(peak_alpha), 2),
        gap=round(gap, 4),
        recovery_pp=round(recovery_pp, 4),
        recovery_pct_of_gap=round(recovery_pct, 1) if not np.isnan(recovery_pct) else float("nan"),
    )

qwen_metrics = recovery_metrics(qwen_base_overall, qwen_overall, "Qwen2.5-VL-3B-biomed (reference)")
llava_metrics = recovery_metrics(llava_base_acc, llava_overall, "LLaVA-NeXT-Llama3-8B-biomed")
mllama_metrics = recovery_metrics(mllama_base_acc, mllama_overall, "Llama-3.2-V-11B-biomed")

# ------------ Write summary CSV ------------------------------------------
out_dir = ROOT_DIR / "results_vlm_exp14_crossfam_causal"
out_dir.mkdir(parents=True, exist_ok=True)
summary_rows = [qwen_metrics, llava_metrics, mllama_metrics]
summary_df = pd.DataFrame(summary_rows)
summary_df.to_csv(out_dir / "cross_family_recovery_summary.csv", index=False)
print(f"\nWrote summary CSV -> {out_dir / 'cross_family_recovery_summary.csv'}")

# ------------ Figure: 3-family dose-response panel -----------------------
fig_dir = ROOT_DIR / "docs" / "EMNLP-paper" / "paper" / "figures"
fig_dir.mkdir(parents=True, exist_ok=True)

fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=False)
fig.suptitle("Cross-Family Causal Restoration (MMStar, N=600, biomed)", fontsize=12)

families_data = [
    ("Qwen2.5-VL-3B", qwen_base_overall, qwen_overall, qwen_metrics),
    ("LLaVA-NeXT-Llama3-8B", llava_base_acc, llava_overall, llava_metrics),
    ("Llama-3.2-V-11B (Mllama)", mllama_base_acc, mllama_overall, mllama_metrics),
]

for ax, (name, base_acc, df, metrics) in zip(axes, families_data):
    alphas = df["alpha"].values
    accs = df["value"].values

    ax.plot(alphas, accs, "o-", color="#2196F3", linewidth=2, markersize=6, label="FT + matched trace")
    ax.axhline(y=base_acc, color="#4CAF50", linestyle="--", linewidth=1.5, label=f"Base = {base_acc:.3f}")
    ax.axhline(y=accs[0], color="#F44336", linestyle=":", linewidth=1.5, label=f"FT(α=0) = {accs[0]:.3f}")

    # Mark peak
    peak_idx = np.argmax(accs)
    ax.scatter([alphas[peak_idx]], [accs[peak_idx]], s=120, color="#FF9800", zorder=5,
               label=f"Peak {accs[peak_idx]:.3f} @ α={alphas[peak_idx]:.1f}")

    ax.set_title(f"{name}\n"
                 f"Recovery: {metrics['recovery_pp']:+.3f} ({metrics['recovery_pct_of_gap']:.1f}% of gap)",
                 fontsize=9)
    ax.set_xlabel("α (ablation strength)", fontsize=9)
    ax.set_ylabel("MMStar Overall Accuracy", fontsize=9)
    ax.legend(fontsize=7, loc="lower left")
    ax.set_xlim(-0.1, 1.1)
    y_min = min(min(accs), 0) - 0.02
    y_max = max(base_acc, max(accs)) + 0.04
    ax.set_ylim(y_min, y_max)
    ax.grid(True, alpha=0.3)

plt.tight_layout()
for ext in ["png", "pdf"]:
    fig_path = fig_dir / f"fig_app_cross_family_recovery.{ext}"
    plt.savefig(str(fig_path), dpi=150, bbox_inches="tight")
    print(f"Saved figure -> {fig_path}")

plt.close()
print("\nDone.")
