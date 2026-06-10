"""Customer segmentation using RFM analysis and K-Means clustering."""

from __future__ import annotations

import joblib
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from src.config import SEGMENTATION_MODEL_PATH
from src.preprocessing import build_customer_features


def _segment_feature_columns(features: pd.DataFrame) -> list[str]:
    return ["recency", "frequency", "monetary", "avg_order_value", "purchase_velocity"]


def train_segmentation_model(
    features: pd.DataFrame,
    n_clusters: int = 5,
    random_state: int = 42,
) -> dict:
    """Fit K-Means on RFM-derived features and persist the model."""
    cols = _segment_feature_columns(features)
    X = features[cols].values
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
    labels = model.fit_predict(X_scaled)

    artifact = {
        "model": model,
        "scaler": scaler,
        "feature_columns": cols,
        "n_clusters": n_clusters,
    }
    joblib.dump(artifact, SEGMENTATION_MODEL_PATH)
    return artifact, labels


def load_segmentation_model() -> dict | None:
    if SEGMENTATION_MODEL_PATH.exists():
        return joblib.load(SEGMENTATION_MODEL_PATH)
    return None


def predict_segments(features: pd.DataFrame, artifact: dict | None = None) -> pd.Series:
    """Assign cluster labels to customers."""
    artifact = artifact or load_segmentation_model()
    if artifact is None:
        artifact, _ = train_segmentation_model(features)

    cols = artifact["feature_columns"]
    X_scaled = artifact["scaler"].transform(features[cols].values)
    return pd.Series(
        artifact["model"].predict(X_scaled),
        index=features.index,
        name="segment_id",
    )


def label_segments(features: pd.DataFrame, segment_ids: pd.Series) -> pd.DataFrame:
    """Map cluster IDs to business-friendly segment names based on RFM centroids."""
    labeled = features.copy()
    labeled["segment_id"] = segment_ids.values

    centroid_stats = (
        labeled.groupby("segment_id")[["recency", "frequency", "monetary"]]
        .mean()
        .reset_index()
    )

    def rank_segment(row: pd.Series) -> str:
        r, f, m = row["recency"], row["frequency"], row["monetary"]
        if r <= centroid_stats["recency"].quantile(0.33) and f >= centroid_stats["frequency"].quantile(
            0.66
        ):
            return "Champions"
        if r <= centroid_stats["recency"].quantile(0.5) and m >= centroid_stats["monetary"].quantile(0.66):
            return "Loyal"
        if r >= centroid_stats["recency"].quantile(0.66) and f <= centroid_stats["frequency"].quantile(0.33):
            return "At Risk"
        if f <= centroid_stats["frequency"].quantile(0.25):
            return "New Customers"
        return "Hibernating"

    name_map = {
        row["segment_id"]: rank_segment(row) for _, row in centroid_stats.iterrows()
    }
    labeled["segment_name"] = labeled["segment_id"].map(name_map)
    return labeled


def run_segmentation(features: pd.DataFrame | None = None, df_transactions=None) -> pd.DataFrame:
    """End-to-end segmentation pipeline."""
    if features is None:
        from src.preprocessing import load_transactions

        df = df_transactions or load_transactions()
        features = build_customer_features(df)

    artifact, _ = train_segmentation_model(features)
    segment_ids = predict_segments(features, artifact)
    return label_segments(features, segment_ids)


def segment_summary(segmented: pd.DataFrame) -> pd.DataFrame:
    """Aggregate metrics per customer segment."""
    return (
        segmented.groupby("segment_name")
        .agg(
            customers=("customer_id", "count"),
            avg_recency=("recency", "mean"),
            avg_frequency=("frequency", "mean"),
            avg_monetary=("monetary", "mean"),
            total_revenue=("monetary", "sum"),
        )
        .round(2)
        .sort_values("total_revenue", ascending=False)
        .reset_index()
    )
