"""Standalone topological outcome-shift and non-regression audit (Section 5.1).

Classifies each table graph into one of three thresholded outcome-shift
categories governed by tolerance ``eps`` (default: 0.01 = 1 pp in Topology F1):
  - improved  : delta > +eps
  - unchanged : |delta| <= eps
  - degraded  : delta < -eps

Reports outcome-shift counts and percentages, non-regression rate
((improved + unchanged) / total), directional improvement ratio
(improved / (improved + degraded)), median and IQR of gains and losses,
residual-error shares (final F1 < 1.0), and threshold sensitivity across
eps in {0.005, 0.01, 0.02}.

Usage:
    python 03_statistical_scripts/outcome_shift_audit.py --raw-csv path/to/baseline.csv --fw-csv path/to/framework.csv
"""

from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd


SENSITIVITY_EPSILONS: tuple[float, ...] = (0.005, 0.01, 0.02)


def _median_and_iqr(arr: np.ndarray) -> tuple[float, float]:
    if len(arr) == 0:
        return 0.0, 0.0
    q25, q50, q75 = np.percentile(arr, [25, 50, 75])
    return float(q50), float(q75 - q25)


def classify_outcome_shift(delta: float, eps: float = 0.01) -> str:
    """Assign a single table delta to improved, unchanged, or degraded."""
    if delta > eps:
        return "improved"
    if delta < -eps:
        return "degraded"
    return "unchanged"


def run_outcome_shift_audit(
    deltas: Sequence[float] | np.ndarray,
    final_f1s: Sequence[float] | np.ndarray,
    eps: float = 0.01,
) -> dict:
    """Compute the Section 5.1 outcome-shift, non-regression, and sensitivity metrics.

    Parameters
    ----------
    deltas : Sequence[float] | np.ndarray
        Paired Topology F1 shifts (framework_F1 - baseline_F1), one per table.
    final_f1s : Sequence[float] | np.ndarray
        Final reconciled Topology F1 scores corresponding elementwise to ``deltas``.
    eps : float
        Outcome-shift dead-zone threshold (default: 0.01).

    Returns
    -------
    dict
        Structured audit summary containing category counts, rates, gain/loss
        medians and IQRs, residual-error shares, and epsilon sensitivity.
    """
    delta_arr = np.asarray(deltas, dtype=float)
    final_arr = np.asarray(final_f1s, dtype=float)
    if len(delta_arr) != len(final_arr):
        raise ValueError(
            f"Length mismatch: got {len(delta_arr)} deltas and {len(final_arr)} final_f1s."
        )
    total = int(len(delta_arr))
    if total == 0:
        raise ValueError("Input arrays must contain at least one table observation.")

    improved_mask = delta_arr > eps
    degraded_mask = delta_arr < -eps
    unchanged_mask = (~improved_mask) & (~degraded_mask)

    n_improved = int(np.sum(improved_mask))
    n_unchanged = int(np.sum(unchanged_mask))
    n_degraded = int(np.sum(degraded_mask))

    non_regression_rate = (n_improved + n_unchanged) / total
    directional_denom = n_improved + n_degraded
    directional_improvement_ratio = (
        n_improved / directional_denom if directional_denom > 0 else 0.0
    )

    imp_deltas = delta_arr[improved_mask]
    deg_deltas = delta_arr[degraded_mask]
    imp_med, imp_iqr = _median_and_iqr(imp_deltas)
    deg_med, deg_iqr = _median_and_iqr(deg_deltas)

    # Residual-error analysis (final F1 < 1.0 vs exact F1 == 1.0)
    imp_finals = final_arr[improved_mask]
    unc_finals = final_arr[unchanged_mask]
    imp_perfect = int(np.sum(imp_finals >= 1.0 - 1e-12))
    imp_residual = n_improved - imp_perfect
    unc_residual = int(np.sum(unc_finals < 1.0 - 1e-12))

    # Threshold sensitivity across eps in {0.005, 0.01, 0.02}
    eps_sensitivity: dict[float, dict[str, float | int]] = {}
    for e in SENSITIVITY_EPSILONS:
        c_imp = int(np.sum(delta_arr > e))
        c_deg = int(np.sum(delta_arr < -e))
        c_unc = total - c_imp - c_deg
        ratio = c_imp / (c_imp + c_deg) if (c_imp + c_deg) > 0 else 0.0
        eps_sensitivity[e] = {
            "improved": c_imp,
            "unchanged": c_unc,
            "degraded": c_deg,
            "directional_improvement_ratio": ratio,
        }
    ratio_pcts = [
        float(v["directional_improvement_ratio"]) * 100.0
        for v in eps_sensitivity.values()
    ]
    eps_max_variation_pp = float(max(ratio_pcts) - min(ratio_pcts))

    return {
        "total": total,
        "epsilon": float(eps),
        "improved": n_improved,
        "unchanged": n_unchanged,
        "degraded": n_degraded,
        "improved_pct": n_improved / total * 100.0,
        "unchanged_pct": n_unchanged / total * 100.0,
        "degraded_pct": n_degraded / total * 100.0,
        "non_regression_rate": non_regression_rate,
        "non_regression_pct": non_regression_rate * 100.0,
        "directional_improvement_ratio": directional_improvement_ratio,
        "directional_improvement_ratio_pct": directional_improvement_ratio * 100.0,
        "mean_delta": float(np.mean(delta_arr)),
        "median_delta": float(np.median(delta_arr)),
        "improved_median_pp": imp_med * 100.0,
        "improved_iqr_pp": imp_iqr * 100.0,
        "improved_max_delta": float(np.max(imp_deltas)) if len(imp_deltas) else 0.0,
        "degraded_median_pp": deg_med * 100.0,
        "degraded_iqr_pp": deg_iqr * 100.0,
        "degraded_min_delta": float(np.min(deg_deltas)) if len(deg_deltas) else 0.0,
        "improved_perfect_count": imp_perfect,
        "improved_perfect_pct": (imp_perfect / n_improved * 100.0) if n_improved else 0.0,
        "improved_residual_error_count": imp_residual,
        "improved_residual_error_pct": (imp_residual / n_improved * 100.0) if n_improved else 0.0,
        "unchanged_residual_error_count": unc_residual,
        "unchanged_residual_error_pct": (unc_residual / n_unchanged * 100.0) if n_unchanged else 0.0,
        "eps_sensitivity": eps_sensitivity,
        "eps_max_variation_pp": eps_max_variation_pp,
    }


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    parser = argparse.ArgumentParser(
        description="Section 5.1 outcome-shift and non-regression audit."
    )
    parser.add_argument(
        "--raw-csv",
        type=Path,
        required=True,
        help="Baseline per-table CSV with columns PMC_ID, Matched_Golden_ID, Topology_F1.",
    )
    parser.add_argument(
        "--fw-csv",
        type=Path,
        required=True,
        help="Framework per-table CSV with columns PMC_ID, Matched_Golden_ID, Topology_F1.",
    )
    parser.add_argument(
        "--epsilon",
        type=float,
        default=0.01,
        help="Outcome-shift tolerance threshold epsilon (default: 0.01).",
    )
    parser.add_argument(
        "--out-csv",
        type=Path,
        default=None,
        help="Optional path to save per-table outcome-shift audit CSV (nothing written by default).",
    )
    args = parser.parse_args()

    raw_df = pd.read_csv(args.raw_csv)
    fw_df = pd.read_csv(args.fw_csv)
    merged = raw_df.merge(
        fw_df,
        on=["PMC_ID", "Matched_Golden_ID"],
        suffixes=("_raw", "_fw"),
        how="inner",
    )
    merged["baseline_f1"] = merged["Topology_F1_raw"].astype(float)
    merged["framework_f1"] = merged["Topology_F1_fw"].astype(float)
    merged["delta_f1"] = merged["framework_f1"] - merged["baseline_f1"]
    merged["outcome_category"] = merged["delta_f1"].apply(
        lambda d: classify_outcome_shift(float(d), eps=args.epsilon)
    )

    s = run_outcome_shift_audit(
        deltas=merged["delta_f1"].to_numpy(),
        final_f1s=merged["framework_f1"].to_numpy(),
        eps=args.epsilon,
    )

    print("=" * 74)
    print("  TOPOLOGICAL OUTCOME-SHIFT & NON-REGRESSION AUDIT (SECTION 5.1)")
    print("=" * 74)
    print(f"Tables audited               : {s['total']} (epsilon = +/-{s['epsilon']:.3f})")
    print(f"  Improved  (delta > +eps)   : {s['improved']:>4} ({s['improved_pct']:5.2f}%)")
    print(f"  Unchanged (|delta| <= eps) : {s['unchanged']:>4} ({s['unchanged_pct']:5.2f}%)")
    print(f"  Degraded  (delta < -eps)   : {s['degraded']:>4} ({s['degraded_pct']:5.2f}%)")
    print(
        f"  Non-regression rate        : {s['improved'] + s['unchanged']}/{s['total']} "
        f"({s['non_regression_pct']:.2f}%)"
    )
    print(f"  Directional imp. ratio     : {s['directional_improvement_ratio_pct']:.2f}%")
    print(f"  Mean / median F1 delta     : {s['mean_delta']:+.4f} / {s['median_delta']:+.4f}")
    print(
        f"  Improved median / IQR      : {s['improved_median_pp']:+.2f} pp / "
        f"{s['improved_iqr_pp']:.2f} pp (max {s['improved_max_delta']:+.4f})"
    )
    print(
        f"  Improved residual (F1<1.0) : {s['improved_residual_error_count']}/{s['improved']} "
        f"({s['improved_residual_error_pct']:.2f}%)"
    )
    print(
        f"  Unchanged residual (F1<1.0): {s['unchanged_residual_error_count']}/{s['unchanged']} "
        f"({s['unchanged_residual_error_pct']:.2f}%)"
    )
    print(
        f"  Degraded median / IQR      : {s['degraded_median_pp']:+.2f} pp / "
        f"{s['degraded_iqr_pp']:.2f} pp (worst {s['degraded_min_delta']:+.4f})"
    )
    print("\nEpsilon sensitivity (improved / (improved + degraded)):")
    for e, info in s["eps_sensitivity"].items():
        print(
            f"  eps={e:.3f}: improved={info['improved']:>3}, unchanged={info['unchanged']:>3}, "
            f"degraded={info['degraded']:>3}, ratio={float(info['directional_improvement_ratio']) * 100:.2f}%"
        )
    print(f"  Max variation across eps in {{0.005, 0.01, 0.02}}: {s['eps_max_variation_pp']:.2f} pp")
    print("=" * 74)

    if args.out_csv is not None:
        args.out_csv.parent.mkdir(parents=True, exist_ok=True)
        out_cols = [
            "PMC_ID",
            "Matched_Golden_ID",
            "baseline_f1",
            "framework_f1",
            "delta_f1",
            "outcome_category",
        ]
        merged[out_cols].sort_values("delta_f1", ascending=False).to_csv(args.out_csv, index=False)
        print(f"Per-table outcome-shift audit saved to: {args.out_csv}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
