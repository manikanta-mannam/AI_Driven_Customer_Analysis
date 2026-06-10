"""FastAPI backend for programmatic access to customer analytics."""

from __future__ import annotations

import sys
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ab_testing import ab_test_summary_table, analyze_ab_test, ensure_ab_test_data, variant_aggregates
from src.churn import build_churn_features, churn_summary, predict_churn, train_churn_model
from src.preprocessing import build_customer_features, get_summary_statistics, load_transactions
from src.prediction import predict_purchase_probability, train_purchase_model
from src.recommendations import generate_recommendations, personalize_for_customer
from src.segmentation import run_segmentation, segment_summary

app = FastAPI(
    title="AI Customer Analysis API",
    description="REST API for segmentation, purchase/churn prediction, A/B testing, and personalization.",
    version="2.0.0",
)

_df = None
_features = None
_segmented = None
_predictions = None
_churn_predictions = None


def _ensure_pipeline():
    global _df, _features, _segmented, _predictions, _churn_predictions
    if _df is None:
        _df = load_transactions()
        _features = build_customer_features(_df)
        _segmented = run_segmentation(_features)
        train_purchase_model(_features)
        _predictions = predict_purchase_probability(_features)
        churn_features = build_churn_features(_df, _features)
        train_churn_model(churn_features)
        _churn_predictions = predict_churn(churn_features)


@app.on_event("startup")
def startup():
    _ensure_pipeline()


@app.get("/health")
def health():
    return {"status": "ok", "version": "2.0.0"}


@app.get("/summary")
def summary():
    _ensure_pipeline()
    return get_summary_statistics(_df)


@app.get("/segments")
def segments():
    _ensure_pipeline()
    return segment_summary(_segmented).to_dict(orient="records")


@app.get("/segments/{customer_id}")
def customer_segment(customer_id: int):
    _ensure_pipeline()
    row = _segmented[_segmented["customer_id"] == customer_id]
    if row.empty:
        raise HTTPException(status_code=404, detail="Customer not found")
    return row.iloc[0].to_dict()


@app.get("/predictions")
def predictions(limit: int = 100):
    _ensure_pipeline()
    return _predictions.head(limit).to_dict(orient="records")


@app.get("/predictions/{customer_id}")
def customer_prediction(customer_id: int):
    _ensure_pipeline()
    row = _predictions[_predictions["customer_id"] == customer_id]
    if row.empty:
        raise HTTPException(status_code=404, detail="Customer not found")
    return row.iloc[0].to_dict()


@app.get("/churn")
def churn_predictions(limit: int = 100):
    _ensure_pipeline()
    return _churn_predictions.head(limit).to_dict(orient="records")


@app.get("/churn/summary")
def churn_summary_endpoint():
    _ensure_pipeline()
    return churn_summary(_churn_predictions, _segmented).to_dict(orient="records")


@app.get("/churn/{customer_id}")
def customer_churn(customer_id: int):
    _ensure_pipeline()
    row = _churn_predictions[_churn_predictions["customer_id"] == customer_id]
    if row.empty:
        raise HTTPException(status_code=404, detail="Customer not found")
    return row.iloc[0].to_dict()


@app.get("/ab-test")
def ab_test_analysis(confidence: float = Query(0.95, ge=0.5, le=0.99)):
    ab_df = ensure_ab_test_data()
    results = analyze_ab_test(ab_df, confidence_level=confidence)
    return {
        "aggregates": variant_aggregates(ab_df).to_dict(orient="records"),
        "results": ab_test_summary_table(results).to_dict(orient="records"),
    }


@app.get("/recommendations")
def recommendations():
    _ensure_pipeline()
    recs = generate_recommendations(_segmented, _df, _predictions)
    return recs.to_dict(orient="records")


@app.get("/customers/{customer_id}/insights")
def customer_insights(customer_id: int):
    _ensure_pipeline()
    result = personalize_for_customer(customer_id, _segmented, _df, _predictions)
    if "error" in result:
        raise HTTPException(status_code=404, detail=result["error"])
    churn_row = _churn_predictions[_churn_predictions["customer_id"] == customer_id]
    if not churn_row.empty:
        result["churn_probability"] = float(churn_row.iloc[0]["churn_probability"])
        result["churn_risk"] = str(churn_row.iloc[0]["churn_risk"])
    return result


class CustomerFeatures(BaseModel):
    recency: int = Field(ge=0)
    frequency: int = Field(ge=1)
    monetary: float = Field(ge=0)
    avg_order_value: float = Field(ge=0)
    total_quantity: int = Field(ge=1)
    customer_tenure_days: int = Field(ge=0)
    purchase_velocity: float = Field(ge=0)
    days_since_signup: int = Field(ge=0)


@app.post("/predict")
def predict_single(features: CustomerFeatures):
    _ensure_pipeline()
    from src.prediction import load_prediction_model
    import pandas as pd

    artifact = load_prediction_model()
    if artifact is None:
        raise HTTPException(status_code=503, detail="Model not trained")

    row = pd.DataFrame([features.model_dump()])
    proba = float(artifact["model"].predict_proba(row)[0, 1])
    return {
        "purchase_probability": round(proba, 4),
        "predicted_will_purchase": proba >= 0.5,
        "risk_tier": "High" if proba >= 0.6 else ("Medium" if proba >= 0.3 else "Low"),
    }
