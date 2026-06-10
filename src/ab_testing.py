"""A/B test analysis for marketing campaigns and product experiments."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from src.config import AB_TEST_PATH


@dataclass
class ABTestResult:
    metric: str
    control_mean: float
    treatment_mean: float
    lift_pct: float
    p_value: float
    significant: bool
    confidence_level: float
    test_type: str
    control_n: int
    treatment_n: int


def generate_ab_test_data(
    n_per_group: int = 5000,
    control_conversion: float = 0.08,
    treatment_conversion: float = 0.095,
    control_revenue: float = 42.0,
    treatment_revenue: float = 47.5,
    seed: int = 42,
) -> pd.DataFrame:
    """Simulate a marketing A/B test (e.g. email subject line or discount offer)."""
    rng = np.random.default_rng(seed)

    control_conv = rng.random(n_per_group) < control_conversion
    treatment_conv = rng.random(n_per_group) < treatment_conversion

    control_revenue_draws = np.where(
        control_conv,
        rng.normal(control_revenue, 15, n_per_group),
        0.0,
    )
    treatment_revenue_draws = np.where(
        treatment_conv,
        rng.normal(treatment_revenue, 15, n_per_group),
        0.0,
    )

    df = pd.concat(
        [
            pd.DataFrame(
                {
                    "user_id": range(1, n_per_group + 1),
                    "variant": "control",
                    "converted": control_conv.astype(int),
                    "revenue": np.maximum(control_revenue_draws, 0).round(2),
                    "campaign": "Summer Promo 2026",
                }
            ),
            pd.DataFrame(
                {
                    "user_id": range(n_per_group + 1, 2 * n_per_group + 1),
                    "variant": "treatment",
                    "converted": treatment_conv.astype(int),
                    "revenue": np.maximum(treatment_revenue_draws, 0).round(2),
                    "campaign": "Summer Promo 2026",
                }
            ),
        ],
        ignore_index=True,
    )
    return df


def ensure_ab_test_data(path: Path | str = AB_TEST_PATH, **kwargs) -> pd.DataFrame:
    path = Path(path)
    if path.exists():
        return pd.read_csv(path)
    df = generate_ab_test_data(**kwargs)
    df.to_csv(path, index=False)
    return df



def _two_proportion_ztest(control: pd.Series, treatment: pd.Series) -> tuple[float, float]:
    n1, n2 = len(control), len(treatment)
    p1, p2 = control.mean(), treatment.mean()
    pooled = (control.sum() + treatment.sum()) / (n1 + n2)
    se = np.sqrt(pooled * (1 - pooled) * (1 / n1 + 1 / n2))
    if se == 0:
        return 0.0, 1.0
    z = (p2 - p1) / se
    p_value = 2 * (1 - stats.norm.cdf(abs(z)))
    return float(p2 - p1), float(p_value)


def analyze_ab_test(
    df: pd.DataFrame,
    variant_col: str = "variant",
    control_label: str = "control",
    treatment_label: str = "treatment",
    confidence_level: float = 0.95,
) -> dict:
    """Run statistical analysis on conversion rate and revenue per user."""
    control = df[df[variant_col] == control_label]
    treatment = df[df[variant_col] == treatment_label]

    if control.empty or treatment.empty:
        raise ValueError("Both control and treatment groups must have observations.")

    alpha = 1 - confidence_level
    conv_diff, conv_p = _two_proportion_ztest(control["converted"], treatment["converted"])
    conv_lift = (conv_diff / control["converted"].mean() * 100) if control["converted"].mean() else 0.0

    rev_tstat, rev_p = stats.ttest_ind(treatment["revenue"], control["revenue"], equal_var=False)
    rev_lift = (
        (treatment["revenue"].mean() - control["revenue"].mean()) / control["revenue"].mean() * 100
        if control["revenue"].mean()
        else 0.0
    )

    results = {
        "conversion": ABTestResult(
            metric="conversion_rate",
            control_mean=round(float(control["converted"].mean()), 4),
            treatment_mean=round(float(treatment["converted"].mean()), 4),
            lift_pct=round(conv_lift, 2),
            p_value=round(conv_p, 4),
            significant=conv_p < alpha,
            confidence_level=confidence_level,
            test_type="two-proportion z-test",
            control_n=len(control),
            treatment_n=len(treatment),
        ),
        "revenue_per_user": ABTestResult(
            metric="revenue_per_user",
            control_mean=round(float(control["revenue"].mean()), 2),
            treatment_mean=round(float(treatment["revenue"].mean()), 2),
            lift_pct=round(rev_lift, 2),
            p_value=round(float(rev_p), 4),
            significant=bool(rev_p < alpha),
            confidence_level=confidence_level,
            test_type="Welch's t-test",
            control_n=len(control),
            treatment_n=len(treatment),
        ),
    }
    return results


def ab_test_summary_table(results: dict) -> pd.DataFrame:
    rows = []
    for key, r in results.items():
        rows.append(
            {
                "metric": r.metric,
                "control": r.control_mean,
                "treatment": r.treatment_mean,
                "lift_%": r.lift_pct,
                "p_value": r.p_value,
                "significant": r.significant,
                "test": r.test_type,
            }
        )
    return pd.DataFrame(rows)


def variant_aggregates(df: pd.DataFrame, variant_col: str = "variant") -> pd.DataFrame:
    return (
        df.groupby(variant_col)
        .agg(
            users=("user_id", "count"),
            conversions=("converted", "sum"),
            conversion_rate=("converted", "mean"),
            total_revenue=("revenue", "sum"),
            revenue_per_user=("revenue", "mean"),
        )
        .round(4)
        .reset_index()
    )
