"""Load and normalize real-world retail datasets (e.g. Kaggle Online Retail)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.config import (
    DEFAULT_DATA_PATH,
    KAGGLE_NORMALIZED_PATH,
    KAGGLE_RAW_PATH,
)

KAGGLE_COLUMN_ALIASES = {
    "invoice_no": "InvoiceNo",
    "invoiceno": "InvoiceNo",
    "stock_code": "StockCode",
    "stockcode": "StockCode",
    "description": "Description",
    "quantity": "Quantity",
    "invoice_date": "InvoiceDate",
    "invoicedate": "InvoiceDate",
    "unit_price": "UnitPrice",
    "unitprice": "UnitPrice",
    "customer_id": "CustomerID",
    "customerid": "CustomerID",
    "country": "Country",
}


def _normalize_kaggle_columns(df: pd.DataFrame) -> pd.DataFrame:
    rename_map = {}
    for col in df.columns:
        key = col.strip().lower().replace(" ", "_")
        if key in KAGGLE_COLUMN_ALIASES:
            rename_map[col] = KAGGLE_COLUMN_ALIASES[key]
    return df.rename(columns=rename_map)


def transform_online_retail(df: pd.DataFrame) -> pd.DataFrame:
    """
    Transform Kaggle 'Online Retail' / 'Online Retail II' CSV to platform schema.

    Expected source columns: InvoiceNo, StockCode, Description, Quantity,
    InvoiceDate, UnitPrice, CustomerID, Country.
    """
    df = _normalize_kaggle_columns(df.copy())
    required = {"InvoiceNo", "Quantity", "InvoiceDate", "UnitPrice", "CustomerID"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Online Retail CSV missing columns: {sorted(missing)}")

    df = df.dropna(subset=["CustomerID", "InvoiceDate", "Quantity", "UnitPrice"])
    df["CustomerID"] = df["CustomerID"].astype(int)
    df = df[~df["InvoiceNo"].astype(str).str.startswith("C")]  # exclude credit notes
    df = df[df["Quantity"] > 0]
    df = df[df["UnitPrice"] > 0]

    df["transaction_date"] = pd.to_datetime(df["InvoiceDate"], dayfirst=True, errors="coerce")
    df = df.dropna(subset=["transaction_date"])
    df["amount"] = (df["Quantity"] * df["UnitPrice"]).round(2)

    if "Description" in df.columns:
        df["product_category"] = df["Description"].fillna("Unknown").str.slice(0, 40)
    else:
        df["product_category"] = df.get("StockCode", "General").astype(str)

    first_purchase = df.groupby("CustomerID")["transaction_date"].transform("min")
    rng = np.random.default_rng(42)

    normalized = pd.DataFrame(
        {
            "customer_id": df["CustomerID"].astype(int),
            "transaction_id": df["InvoiceNo"].astype(str) + "-" + df.index.astype(str),
            "transaction_date": df["transaction_date"],
            "amount": df["amount"],
            "quantity": df["Quantity"].astype(int),
            "product_category": df["product_category"],
            "channel": "Online",
            "age": rng.integers(25, 65, size=len(df)),
            "gender": rng.choice(["M", "F"], size=len(df)),
            "region": df["Country"].fillna("Unknown") if "Country" in df.columns else "Unknown",
            "signup_date": first_purchase,
            "data_source": "kaggle_online_retail",
        }
    )
    return normalized.sort_values("transaction_date").reset_index(drop=True)


def import_kaggle_online_retail(
    source_path: Path | str | None = None,
    output_path: Path | str = KAGGLE_NORMALIZED_PATH,
) -> pd.DataFrame:
    """Read raw Kaggle CSV and write normalized platform-format CSV."""
    source_path = Path(source_path or KAGGLE_RAW_PATH)
    if not source_path.exists():
        raise FileNotFoundError(
            f"Place the Kaggle Online Retail CSV at: {source_path}\n"
            "Download from: https://www.kaggle.com/datasets/vijayuv/onlineretail"
        )
    raw = pd.read_csv(source_path, encoding="latin-1")
    normalized = transform_online_retail(raw)
    output_path = Path(output_path)
    normalized.to_csv(output_path, index=False)
    return normalized


def detect_data_source(path: Path) -> str:
    if "online_retail" in path.name.lower():
        return "kaggle_online_retail"
    return "synthetic"


def load_dataset(
    path: Path | str | None = None,
    prefer_kaggle: bool = True,
) -> pd.DataFrame:
    """
    Load customer transactions from the best available source.

    Priority: explicit path > normalized Kaggle > default synthetic CSV.
    """
    if path is not None:
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(path)
        if path.suffix == ".csv":
            df = pd.read_csv(path, parse_dates=["transaction_date", "signup_date"], low_memory=False)
            if "customer_id" not in df.columns and "CustomerID" in df.columns:
                return transform_online_retail(df)
            return df
        raise ValueError(f"Unsupported file type: {path}")

    if prefer_kaggle and KAGGLE_NORMALIZED_PATH.exists():
        return pd.read_csv(
            KAGGLE_NORMALIZED_PATH,
            parse_dates=["transaction_date", "signup_date"],
        )

    if KAGGLE_RAW_PATH.exists():
        return import_kaggle_online_retail()

    from src.data_generator import ensure_sample_data

    return ensure_sample_data(DEFAULT_DATA_PATH)
