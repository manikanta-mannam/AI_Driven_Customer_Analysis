"""Data loading and feature engineering for customer analytics."""

from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd

from src.config import DEFAULT_DATA_PATH
from src.dataset_loader import load_dataset


def load_transactions(path=DEFAULT_DATA_PATH) -> pd.DataFrame:
    if path == DEFAULT_DATA_PATH:
        return load_dataset()
    return load_dataset(path)


def compute_rfm(
    df: pd.DataFrame,
    reference_date: datetime | pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Compute Recency, Frequency, Monetary features per customer."""
    reference_date = reference_date or df["transaction_date"].max() + pd.Timedelta(days=1)
    reference_date = pd.Timestamp(reference_date)

    agg_map = {
        "recency": ("transaction_date", lambda x: (reference_date - x.max()).days),
        "frequency": ("transaction_id", "count"),
        "monetary": ("amount", "sum"),
        "avg_order_value": ("amount", "mean"),
        "total_quantity": ("quantity", "sum"),
        "last_purchase": ("transaction_date", "max"),
        "first_purchase": ("transaction_date", "min"),
    }
    for col in ("age", "gender", "region", "signup_date"):
        if col in df.columns:
            agg_map[col] = (col, "first")

    grouped = df.groupby("customer_id").agg(**agg_map)

    if "signup_date" not in grouped.columns:
        grouped["signup_date"] = grouped["first_purchase"]
    for col, default in (("age", 35), ("gender", "Unknown"), ("region", "Unknown")):
        if col not in grouped.columns:
            grouped[col] = default

    grouped["customer_tenure_days"] = (
        reference_date - grouped["signup_date"]
    ).dt.days
    grouped["purchase_span_days"] = (
        grouped["last_purchase"] - grouped["first_purchase"]
    ).dt.days

    return grouped.reset_index()


def build_customer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate transaction-level data into customer-level ML features."""
    rfm = compute_rfm(df)
    channel_prefs = (
        df.groupby(["customer_id", "channel"])
        .size()
        .unstack(fill_value=0)
        .div(df.groupby("customer_id").size(), axis=0)
        .add_prefix("channel_pct_")
    )
    category_prefs = (
        df.groupby(["customer_id", "product_category"])
        .size()
        .unstack(fill_value=0)
        .div(df.groupby("customer_id").size(), axis=0)
        .add_prefix("cat_pct_")
    )

    features = rfm.merge(channel_prefs, on="customer_id", how="left")
    features = features.merge(category_prefs, on="customer_id", how="left")
    features = features.fillna(0)

    features["days_since_signup"] = features["customer_tenure_days"]
    features["purchase_velocity"] = np.where(
        features["purchase_span_days"] > 0,
        features["frequency"] / features["purchase_span_days"],
        features["frequency"],
    )
    features["will_purchase_next_30d"] = _simulate_future_purchase_intent(features)

    return features


def _simulate_future_purchase_intent(features: pd.DataFrame, seed: int = 42) -> pd.Series:
    """Probabilistic purchase label for supervised learning (not deterministic from recency)."""
    rng = np.random.default_rng(seed)
    recency_score = 1 - np.minimum(features["recency"] / 180, 1)
    freq_score = np.minimum(features["frequency"] / 15, 1)
    monetary_score = np.minimum(features["monetary"] / features["monetary"].quantile(0.9), 1)
    velocity_score = np.minimum(features["purchase_velocity"] * 30, 1)

    probability = (
        0.35 * recency_score
        + 0.25 * freq_score
        + 0.20 * monetary_score
        + 0.20 * velocity_score
    )
    return (rng.random(len(features)) < probability).astype(int)


def get_summary_statistics(df: pd.DataFrame) -> dict:
    """Return high-level statistical summary for dashboard."""
    return {
        "total_customers": int(df["customer_id"].nunique()),
        "total_transactions": len(df),
        "total_revenue": round(float(df["amount"].sum()), 2),
        "avg_transaction_value": round(float(df["amount"].mean()), 2),
        "date_range": (
            df["transaction_date"].min().strftime("%Y-%m-%d"),
            df["transaction_date"].max().strftime("%Y-%m-%d"),
        ),
        "top_category": df.groupby("product_category")["amount"].sum().idxmax(),
        "top_channel": df.groupby("channel")["amount"].sum().idxmax(),
        "revenue_by_region": df.groupby("region")["amount"].sum().round(2).to_dict(),
    }
