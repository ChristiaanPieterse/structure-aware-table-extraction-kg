"""Standalone paired table-level statistical analysis script (Section 5.2, Table 2).

Implements the exact statistical testing protocol reported in Section 5.2 of the
IJDAR manuscript using individual tables as independent paired observations:
  1. Shapiro-Wilk normality check on paired shifts (delta = framework - baseline).
  2. Two-sided Wilcoxon signed-rank test with ``zero_method="wilcox"`` when
     deltas violate normality (p <= 0.05), or paired t-test otherwise.
  3. 10,000-resample 95% two-sided percentile bootstrap confidence interval for
     the arithmetic mean paired shift (random_state=42).

Usage:
    python 03_statistical_scripts/statistical_analysis.py --input path/to/per_table_scores.csv
"""

from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.stats as stats


DEFAULT_METRICS_CONFIG: dict[str, dict[str, str]] = {
    "Topology F1": {
        "baseline": "Stage_0_Baseline__Topo_F1",
        "framework": "Stage_3_Full_Framework__Topo_F1",
    },
    "Topology Precision": {
        "baseline": "Stage_0_Baseline__Topo_Prec",
        "framework": "Stage_3_Full_Framework__Topo_Prec",
    },
    "Topology Recall": {
        "baseline": "Stage_0_Baseline__Topo_Rec",
        "framework": "Stage_3_Full_Framework__Topo_Rec",
    },
    "Grid Accuracy": {
        "baseline": "Stage_0_Baseline__Grid_Acc",
        "framework": "Stage_3_Full_Framework__Grid_Acc",
    },
}


def format_ascii_table(rows: list[list[str]], headers: list[str]) -> str:
    str_rows = [[str(c) for c in r] for r in rows]
    widths = [
        max(len(str(h)), *(len(r[i]) for r in str_rows)) if str_rows else len(str(h))
        for i, h in enumerate(headers)
    ]
    sep = "+" + "+".join("-" * (w + 2) for w in widths) + "+"
    lines = [
        sep,
        "| " + " | ".join(str(h).ljust(w) for h, w in zip(headers, widths)) + " |",
        sep.replace("-", "="),
    ]
    for r in str_rows:
        lines.append("| " + " | ".join(r[i].ljust(widths[i]) for i in range(len(headers))) + " |")
        lines.append(sep)
    return "\n".join(lines)


def analyze_paired_scores(
    df: pd.DataFrame,
    metrics_config: dict[str, dict[str, str]] | None = None,
    seed: int = 42,
    n_resamples: int = 10000,
) -> pd.DataFrame:
    """Compute paired significance tests and 95% percentile bootstrap CIs.

    Parameters
    ----------
    df : pd.DataFrame
        Per-table evaluation dataframe with one paired row per table.
    metrics_config : dict[str, dict[str, str]] | None
        Mapping of metric display names to ``{"baseline": col, "framework": col}``.
        Defaults to ``DEFAULT_METRICS_CONFIG``.
    seed : int
        Random seed for deterministic bootstrap resampling (default: 42).
    n_resamples : int
        Number of bootstrap resamples (default: 10000).

    Returns
    -------
    pd.DataFrame
        Summary table with mean baseline/framework scores, mean shift (pp),
        95% percentile bootstrap CI bounds (pp), p-value, Shapiro-Wilk p-value,
        and selected significance test.
    """
    cfg = DEFAULT_METRICS_CONFIG if metrics_config is None else metrics_config
    n_tables = len(df)
    if n_tables < 3:
        raise ValueError(f"At least 3 paired table observations are required; got {n_tables}.")

    records = []
    for metric_name, cols in cfg.items():
        base_col = cols["baseline"]
        fw_col = cols["framework"]
        if base_col not in df.columns or fw_col not in df.columns:
            raise KeyError(
                f"Missing required columns for {metric_name!r}: expected {base_col!r} and {fw_col!r}."
            )

        baseline = df[base_col].to_numpy(dtype=float)
        framework = df[fw_col].to_numpy(dtype=float)
        delta = framework - baseline

        mean_baseline = float(np.mean(baseline))
        mean_framework = float(np.mean(framework))
        mean_delta = float(np.mean(delta))

        if np.all(delta == delta[0]):
            shapiro_p = 1.0 if np.all(delta == 0.0) else 0.0
            ci_low = float(delta[0])
            ci_high = float(delta[0])
        else:
            _, shapiro_p = stats.shapiro(delta)
            shapiro_p = float(shapiro_p)
            boot_res = stats.bootstrap(
                (delta,),
                np.mean,
                method="percentile",
                n_resamples=n_resamples,
                confidence_level=0.95,
                random_state=seed,
            )
            ci_low = float(boot_res.confidence_interval.low)
            ci_high = float(boot_res.confidence_interval.high)

        if np.all(delta == 0.0):
            test_used = "Wilcoxon signed-rank (zero_method='wilcox')"
            sig_p = 1.0
        elif shapiro_p > 0.05:
            test_used = "Paired t-test"
            _, sig_p = stats.ttest_rel(framework, baseline)
            sig_p = float(sig_p)
        else:
            test_used = "Wilcoxon signed-rank (zero_method='wilcox')"
            _, sig_p = stats.wilcoxon(
                framework,
                baseline,
                alternative="two-sided",
                zero_method="wilcox",
            )
            sig_p = float(sig_p)

        records.append(
            {
                "metric": metric_name,
                "n_tables": n_tables,
                "baseline_mean_pct": mean_baseline * 100.0,
                "framework_mean_pct": mean_framework * 100.0,
                "mean_delta_pp": mean_delta * 100.0,
                "ci_low_pp": ci_low * 100.0,
                "ci_high_pp": ci_high * 100.0,
                "p_value": sig_p,
                "shapiro_p": shapiro_p,
                "test_used": test_used,
            }
        )

    return pd.DataFrame(records)


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    parser = argparse.ArgumentParser(
        description="Paired table-level statistical significance and 95% percentile bootstrap CIs (Section 5.2)."
    )
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Path to a per-table CSV with paired baseline and framework columns.",
    )
    parser.add_argument(
        "--out-csv",
        type=Path,
        default=None,
        help="Optional path to save summary results as CSV (nothing written by default).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for bootstrap resampling (default: 42).",
    )
    parser.add_argument(
        "--resamples",
        type=int,
        default=10000,
        help="Number of bootstrap resamples (default: 10000).",
    )
    args = parser.parse_args()

    if not args.input.exists():
        raise FileNotFoundError(f"Input CSV not found: {args.input}")

    df = pd.read_csv(args.input)
    summary = analyze_paired_scores(df, seed=args.seed, n_resamples=args.resamples)

    headers = [
        "Metric",
        "N",
        "Baseline (%)",
        "Framework (%)",
        "Delta (pp)",
        "95% Bootstrap CI (pp)",
        "p-value",
        "Shapiro-Wilk p",
        "Test Used",
    ]
    rows = [
        [
            r["metric"],
            str(int(r["n_tables"])),
            f"{r['baseline_mean_pct']:.2f}",
            f"{r['framework_mean_pct']:.2f}",
            f"{r['mean_delta_pp']:+.2f}",
            f"[{r['ci_low_pp']:.2f}, {r['ci_high_pp']:.2f}]",
            f"{r['p_value']:.4e}",
            f"{r['shapiro_p']:.4e}",
            r["test_used"],
        ]
        for _, r in summary.iterrows()
    ]
    print(format_ascii_table(rows, headers))

    if args.out_csv is not None:
        args.out_csv.parent.mkdir(parents=True, exist_ok=True)
        summary.to_csv(args.out_csv, index=False)
        print(f"Summary saved to: {args.out_csv}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
