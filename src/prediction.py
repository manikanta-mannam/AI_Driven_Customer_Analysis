"""Predict customer purchase likelihood using supervised ML."""

from __future__ import annotations

import joblib
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from src.config import PREDICTION_MODEL_PATH
from src.preprocessing import build_customer_features


FEATURE_COLUMNS = [
    "recency",
    "frequency",
    "monetary",
    "avg_order_value",
    "total_quantity",
    "customer_tenure_days",
    "purchase_velocity",
    "days_since_signup",
]


def _prepare_xy(features: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    X = features[FEATURE_COLUMNS].copy()
    y = features["will_purchase_next_30d"]
    return X, y


def train_purchase_model(
    features: pd.DataFrame,
    model_type: str = "gradient_boosting",
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict:
    """Train and evaluate a purchase prediction model."""
    X, y = _prepare_xy(features)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    if model_type == "random_forest":
        clf = RandomForestClassifier(n_estimators=100, random_state=random_state)
    else:
        clf = GradientBoostingClassifier(random_state=random_state)

    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    y_prob = clf.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": round(accuracy_score(y_test, y_pred), 4),
        "f1": round(f1_score(y_test, y_pred), 4),
        "roc_auc": round(roc_auc_score(y_test, y_prob), 4),
        "classification_report": classification_report(y_test, y_pred, output_dict=True),
        "model_type": model_type,
        "train_size": len(X_train),
        "test_size": len(X_test),
    }

    artifact = {
        "model": clf,
        "feature_columns": FEATURE_COLUMNS,
        "metrics": metrics,
    }
    joblib.dump(artifact, PREDICTION_MODEL_PATH)
    return artifact


def load_prediction_model() -> dict | None:
    if PREDICTION_MODEL_PATH.exists():
        return joblib.load(PREDICTION_MODEL_PATH)
    return None


def predict_purchase_probability(
    features: pd.DataFrame,
    artifact: dict | None = None,
) -> pd.DataFrame:
    """Return purchase probability and predicted class per customer."""
    artifact = artifact or load_prediction_model()
    if artifact is None:
        artifact = train_purchase_model(features)

    X = features[artifact["feature_columns"]]
    proba = artifact["model"].predict_proba(X)[:, 1]
    pred = (proba >= 0.5).astype(int)

    return pd.DataFrame(
        {
            "customer_id": features["customer_id"].values,
            "purchase_probability": proba.round(4),
            "predicted_will_purchase": pred,
            "risk_tier": pd.cut(
                proba,
                bins=[0, 0.3, 0.6, 1.0],
                labels=["Low", "Medium", "High"],
                include_lowest=True,
            ),
        }
    )


def run_prediction(features: pd.DataFrame | None = None, df_transactions=None) -> tuple[pd.DataFrame, dict]:
    """End-to-end purchase prediction pipeline."""
    if features is None:
        from src.preprocessing import load_transactions

        df = df_transactions or load_transactions()
        features = build_customer_features(df)

    artifact = train_purchase_model(features)
    predictions = predict_purchase_probability(features, artifact)
    return predictions, artifact["metrics"]
