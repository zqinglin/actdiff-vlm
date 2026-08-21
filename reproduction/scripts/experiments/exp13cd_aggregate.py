"""Aggregate Exp 13C + Exp 13D results into EXP13CD_FINDINGS.md.

Reads:
  - results_vlm_exp13c/fiber_localization.csv     (5x5 anchor-shift table)
  - results_vlm_exp13b_paper/exp13b_summary.csv    (updated by Exp13D-eval to
    include the two new rows ``mu_shift_cf_kl_multi`` and ``cf_kl_sameCF``)

Writes:
  - results_vlm_exp13b_paper/EXP13CD_FINDINGS.md
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
EXP13C_CSV = ROOT_DIR / "results_vlm_exp13c" / "fiber_localization.csv"
EXP13B_CSV = ROOT_DIR / "results_vlm_exp13b_paper" / "exp13b_summary.csv"
OUT_MD = ROOT_DIR / "results_vlm_exp13b_paper" / "EXP13CD_FINDINGS.md"

ROW_ORDER = [
    "pure_domain",
    "generic_mixing_1_to_1",
    "mu_shift",
    "cf_kl",
    "mu_shift_cf_kl",
    "mu_shift_cf_kl_multi",
    "cf_kl_sameCF",
]
COL_ORDER = [
    "correct_image",
    "blank_image",
    "gaussian_noise",
    "same_domain_counterfactual_image",
    "cross_domain_counterfactual_image",
]


def _format_pivot(df: pd.DataFrame) -> str:
    pivot = df.pivot(index="adapter", columns="condition", values="anchor_shift_norm")
    rows_present = [r for r in ROW_ORDER if r in pivot.index]
    cols_present = [c for c in COL_ORDER if c in pivot.columns]
    pivot = pivot.reindex(rows_present)[cols_present].round(2)
    header = "| adapter | " + " | ".join(c.replace("_image", "") for c in cols_present) + " |"
    sep = "|" + "|".join(["---"] * (len(cols_present) + 1)) + "|"
    lines = [header, sep]
    for r in rows_present:
        cells = [f"{pivot.loc[r, c]:.2f}" if pd.notna(pivot.loc[r, c]) else "n/a" for c in cols_present]
        lines.append(f"| {r} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _format_exp13b_subset(df: pd.DataFrame) -> str:
    cols = [
        "method",
        "trace_anchor_diff_norm",
        "generic_blank_sensitivity_gap",
        "generic_cross_sensitivity_gap",
        "generic_mean_sensitivity_gap",
        "generic_correct_nll",
    ]
    present = [c for c in cols if c in df.columns]
    sub = df[present].copy()
    sub = sub[sub["method"].isin(ROW_ORDER)]
    sub["__order"] = sub["method"].map({m: i for i, m in enumerate(ROW_ORDER)})
    sub = sub.sort_values("__order").drop(columns="__order")
    for c in present[1:]:
        sub[c] = sub[c].apply(lambda x: f"{x:.3f}" if pd.notna(x) else "n/a")
    header = "| " + " | ".join(present) + " |"
    sep = "|" + "|".join(["---"] * len(present)) + "|"
    body = "\n".join("| " + " | ".join(str(sub.iloc[i][c]) for c in present) + " |" for i in range(len(sub)))
    return "\n".join([header, sep, body])


def main() -> int:
    md_parts: list[str] = ["# Exp 13C + 13D findings\n"]

    # ----- Exp 13C -----
    md_parts.append("## 13C: Fiber-localization of the anchor shift\n")
    md_parts.append(
        "Anchor cell: layer L=21, position P=0 (first response token), N=64 generic-eval samples.\n"
        "Cell value = ||E[h_ft(x,cond)] - E[h_base(x,cond)]||_2 .\n"
    )
    if EXP13C_CSV.exists():
        df_c = pd.read_csv(EXP13C_CSV)
        md_parts.append(_format_pivot(df_c))
        # Quick interpretation
        try:
            piv = df_c.pivot(index="adapter", columns="condition", values="anchor_shift_norm")
            if "cf_kl" in piv.index and "blank_image" in piv.columns:
                blank = piv.loc["cf_kl", "blank_image"]
                others_cols = [c for c in piv.columns if c != "blank_image"]
                others_mean = piv.loc["cf_kl", others_cols].mean()
                md_parts.append(
                    f"\n**B2 (cf_kl) reading:** ||delta|| at blank_image = {blank:.2f}, "
                    f"mean across other 4 conditions = {others_mean:.2f}. "
                    f"Ratio (other/blank) = {others_mean/max(blank,1e-6):.2f}x. "
                    "Larger ratio supports the structural-mismatch claim "
                    "(B2 KL only shrinks delta on its training fiber)."
                )
        except Exception:
            pass
    else:
        md_parts.append(f"_(missing: {EXP13C_CSV})_")
    md_parts.append("")

    # ----- Exp 13D -----
    md_parts.append("\n## 13D: marginalised KL (multi) vs retargeted KL (sameCF)\n")
    if EXP13B_CSV.exists():
        df_b = pd.read_csv(EXP13B_CSV)
        md_parts.append(_format_exp13b_subset(df_b))
        # Direct comparison
        try:
            sub = df_b.set_index("method")
            ref = {}
            for m in [
                "pure_domain", "mu_shift", "cf_kl", "mu_shift_cf_kl",
                "mu_shift_cf_kl_multi", "cf_kl_sameCF",
            ]:
                if m in sub.index:
                    ref[m] = sub.loc[m, "trace_anchor_diff_norm"]
            md_parts.append("")
            md_parts.append("**Anchor-norm comparison (lower = mu pinned closer to base):**")
            md_parts.append("")
            for k, v in ref.items():
                try:
                    md_parts.append(f"- {k}: trace_anchor_diff_norm = {float(v):.3f}")
                except Exception:
                    md_parts.append(f"- {k}: n/a")
        except Exception as exc:
            md_parts.append(f"_(comparison failed: {exc})_")
    else:
        md_parts.append(f"_(missing: {EXP13B_CSV})_")

    # ----- Verdict template -----
    md_parts.append(
        "\n## Verdict (auto-templated; fill in once eval finishes)\n"
        "- **13C fiber localization**: if `cf_kl` row shows ||delta||_blank << "
        "||delta|| on every other condition, the structural-mismatch reading is "
        "supported: B2 only shrinks the conditional patch on the trained fiber.\n"
        "- **13D-multi**: if `mu_shift_cf_kl_multi` matches or beats `mu_shift` "
        "on trace_anchor_diff_norm AND keeps the sensitivity_gap improvement, "
        "marginalising over corruptions recovers most of the B1 effect.\n"
        "- **13D-sameCF**: if `cf_kl_sameCF` still has trace_anchor_diff_norm ~ "
        "B2 (~25), retargeting to the eval corruption is not enough --> the "
        "structural argument is decisive.\n"
    )

    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    OUT_MD.write_text("\n".join(md_parts), encoding="utf-8")
    print(f"[Exp13CD] Wrote {OUT_MD}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
