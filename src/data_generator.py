"""Generate synthetic customer transaction data for demonstration."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.config import DEFAULT_DATA_PATH

PRODUCT_CATEGORIES = [
    "Electronics",
    "Clothing",
    "Home & Garden",
    "Sports",
    "Books",
    "Beauty",
    "Food & Beverage",
]

CHANNELS = ["Web", "Mobile App", "In-Store", "Phone"]
REGIONS = ["North", "South", "East", "West", "Central"]


def generate_customer_transactions(
    n_customers: int = 2000,
    n_transactions: int = 15000,
    seed: int = 42,
) -> pd.DataFrame:
    """Create a realistic synthetic transaction dataset."""
    rng = np.random.default_rng(seed)

    customer_ids = np.arange(1, n_customers + 1)
    ages = rng.integers(18, 75, size=n_customers)
    genders = rng.choice(["M", "F", "Other"], size=n_customers, p=[0.48, 0.48, 0.04])
    regions = rng.choice(REGIONS, size=n_customers)
    signup_days_ago = rng.integers(30, 1095, size=n_customers)

    segment = rng.choice(
        ["high_value", "occasional", "new", "churning", "loyal"],
        size=n_customers,
        p=[0.15, 0.30, 0.20, 0.15, 0.20],
    )

    tx_customer = rng.choice(customer_ids, size=n_transactions, replace=True)
    records = []

    for cust_id in tx_customer:
        idx = cust_id - 1
        profile = segment[idx]
        base_spend = {
            "high_value": rng.uniform(80, 300),
            "occasional": rng.uniform(20, 80),
            "new": rng.uniform(15, 60),
            "churning": rng.uniform(10, 40),
            "loyal": rng.uniform(50, 150),
        }[profile]

        days_ago = int(
            rng.exponential(
                {"high_value": 15, "occasional": 60, "new": 20, "churning": 120, "loyal": 25}[
                    profile
                ]
            )
        )
        days_ago = min(days_ago, signup_days_ago[idx])

        records.append(
            {
                "customer_id": cust_id,
                "transaction_id": len(records) + 1,
                "transaction_date": pd.Timestamp("2026-06-10") - pd.Timedelta(days=days_ago),
                "amount": round(max(5.0, base_spend + rng.normal(0, 15)), 2),
                "quantity": int(rng.integers(1, 6)),
                "product_category": rng.choice(PRODUCT_CATEGORIES),
                "channel": rng.choice(
                    CHANNELS,
                    p=[0.35, 0.30, 0.25, 0.10] if profile != "churning" else [0.50, 0.20, 0.15, 0.15],
                ),
                "age": ages[idx],
                "gender": genders[idx],
                "region": regions[idx],
                "signup_date": pd.Timestamp("2026-06-10") - pd.Timedelta(days=signup_days_ago[idx]),
                "behavior_profile": profile,
            }
        )

    df = pd.DataFrame(records)
    df["transaction_date"] = pd.to_datetime(df["transaction_date"])
    df["signup_date"] = pd.to_datetime(df["signup_date"])
    return df.sort_values("transaction_date").reset_index(drop=True)


def ensure_sample_data(path: Path | str = DEFAULT_DATA_PATH, **kwargs) -> pd.DataFrame:
    """Load existing data or generate and persist sample dataset."""
    path = Path(path)
    if path.exists():
        return pd.read_csv(path, parse_dates=["transaction_date", "signup_date"])
    df = generate_customer_transactions(**kwargs)
    df.to_csv(path, index=False)
    return df
