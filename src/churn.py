"""Customer churn prediction — identify customers at risk of leaving."""

from __future__ import annotations

import joblib
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split

from src.config import CHURN_MODEL_PATH
from src.preprocessing import build_customer_features

CHURN_FEATURE_COLUMNS = [
    "recency",
    "frequency",
    "monetary",
    "avg_order_value",
    "total_quantity",
    "customer_tenure_days",
    "purchase_velocity",
    "days_since_signup",
    "purchase_span_days",
]

CHURN_THRESHOLD_DAYS = 90


def derive_churn_labels(features: pd.DataFrame, threshold_days: int = CHURN_THRESHOLD_DAYS) -> pd.Series:
    """Probabilistic churn label from engagement signals (not deterministic from recency)."""
    import numpy as np

    rng = np.random.default_rng(7)
    recency_score = np.clip(features["recency"] / threshold_days, 0, 1.5)
    freq_score = 1 - np.minimum(features["frequency"] / 12, 1)
    velocity_score = 1 - np.minimum(features["purchase_velocity"] * 30, 1)
    tenure_score = 1 - np.minimum(features["customer_tenure_days"] / 365, 1)

    probability = (
        0.40 * np.clip(recency_score, 0, 1)
        + 0.25 * freq_score
        + 0.20 * velocity_score
        + 0.15 * tenure_score
    )
    if "behavior_profile" in features.columns:
        probability += features["behavior_profile"].eq("churning").astype(float) * 0.15

    probability = np.clip(probability, 0.05, 0.92)
    return (rng.random(len(features)) < probability).astype(int)


def build_churn_features(df: pd.DataFrame, features: pd.DataFrame | None = None) -> pd.DataFrame:
    features = features if features is not None else build_customer_features(df)
    churn_features = features.copy()
    if "behavior_profile" in df.columns:
        profile_map = df.groupby("customer_id")["behavior_profile"].first()
        churn_features = churn_features.merge(
            profile_map.rename("behavior_profile"),
            on="customer_id",
            how="left",
        )
    churn_features["is_churned"] = derive_churn_labels(churn_features)
    return churn_features


def train_churn_model(
    churn_features: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict:
    X = churn_features[CHURN_FEATURE_COLUMNS]
    y = churn_features["is_churned"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    clf = GradientBoostingClassifier(random_state=random_state)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    y_prob = clf.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": round(accuracy_score(y_test, y_pred), 4),
        "f1": round(f1_score(y_test, y_pred), 4),
        "roc_auc": round(roc_auc_score(y_test, y_prob), 4),
        "churn_rate": round(float(y.mean()), 4),
        "threshold_days": CHURN_THRESHOLD_DAYS,
    }

    artifact = {"model": clf, "feature_columns": CHURN_FEATURE_COLUMNS, "metrics": metrics}
    joblib.dump(artifact, CHURN_MODEL_PATH)
    return artifact


def load_churn_model() -> dict | None:
    if CHURN_MODEL_PATH.exists():
        return joblib.load(CHURN_MODEL_PATH)
    return None


def predict_churn(churn_features: pd.DataFrame, artifact: dict | None = None) -> pd.DataFrame:
    artifact = artifact or load_churn_model()
    if artifact is None:
        artifact = train_churn_model(churn_features)

    X = churn_features[artifact["feature_columns"]]
    proba = artifact["model"].predict_proba(X)[:, 1]
    pred = (proba >= 0.5).astype(int)

    return pd.DataFrame(
        {
            "customer_id": churn_features["customer_id"].values,
            "churn_probability": proba.round(4),
            "predicted_churned": pred,
            "churn_risk": pd.cut(
                proba,
                bins=[0, 0.35, 0.65, 1.0],
                labels=["Low", "Medium", "High"],
                include_lowest=True,
            ),
        }
    )


def run_churn_analysis(df: pd.DataFrame, features: pd.DataFrame | None = None) -> tuple[pd.DataFrame, dict]:
    churn_features = build_churn_features(df, features)
    artifact = train_churn_model(churn_features)
    predictions = predict_churn(churn_features, artifact)
    return predictions, artifact["metrics"]


def churn_summary(predictions: pd.DataFrame, segmented: pd.DataFrame) -> pd.DataFrame:
    merged = predictions.merge(
        segmented[["customer_id", "segment_name", "monetary", "recency"]],
        on="customer_id",
    )
    return (
        merged.groupby("segment_name")
        .agg(
            customers=("customer_id", "count"),
            avg_churn_probability=("churn_probability", "mean"),
            predicted_churners=("predicted_churned", "sum"),
            avg_lifetime_value=("monetary", "mean"),
        )
        .round(3)
        .sort_values("avg_churn_probability", ascending=False)
        .reset_index()
    )
