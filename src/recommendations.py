"""Personalization engine: segment-aware product and channel recommendations."""

from __future__ import annotations

import pandas as pd


def _top_categories_for_segment(
    transactions: pd.DataFrame,
    customer_ids: pd.Series,
    n: int = 3,
) -> list[str]:
    subset = transactions[transactions["customer_id"].isin(customer_ids)]
    if subset.empty:
        return transactions["product_category"].value_counts().head(n).index.tolist()
    return subset.groupby("product_category")["amount"].sum().nlargest(n).index.tolist()


def generate_recommendations(
    segmented: pd.DataFrame,
    transactions: pd.DataFrame,
    predictions: pd.DataFrame,
) -> pd.DataFrame:
    """Build actionable recommendations per customer segment."""
    merged = segmented.merge(predictions, on="customer_id", how="left")

    recommendations = []
    for segment_name, group in merged.groupby("segment_name"):
        cust_ids = group["customer_id"]
        top_cats = _top_categories_for_segment(transactions, cust_ids)
        avg_prob = group["purchase_probability"].mean()

        if segment_name == "Champions":
            action = "Reward loyalty with exclusive early access and VIP offers"
            channel = "Mobile App"
        elif segment_name == "Loyal":
            action = "Upsell premium bundles in preferred categories"
            channel = "Web"
        elif segment_name == "At Risk":
            action = "Win-back campaign with personalized discount"
            channel = "Email + Mobile App"
        elif segment_name == "New Customers":
            action = "Onboarding series highlighting top categories"
            channel = "Web"
        else:
            action = "Re-engagement push with limited-time offer"
            channel = "Email"

        recommendations.append(
            {
                "segment": segment_name,
                "customers": len(group),
                "avg_purchase_probability": round(avg_prob, 3),
                "recommended_categories": ", ".join(top_cats),
                "preferred_channel": channel,
                "marketing_action": action,
            }
        )

    return pd.DataFrame(recommendations).sort_values(
        "avg_purchase_probability", ascending=False
    )


def personalize_for_customer(
    customer_id: int,
    segmented: pd.DataFrame,
    transactions: pd.DataFrame,
    predictions: pd.DataFrame,
) -> dict:
    """Return personalized insights for a single customer."""
    row = segmented[segmented["customer_id"] == customer_id]
    if row.empty:
        return {"error": f"Customer {customer_id} not found"}

    pred = predictions[predictions["customer_id"] == customer_id].iloc[0]
    history = transactions[transactions["customer_id"] == customer_id]

    top_cats = history.groupby("product_category")["amount"].sum().nlargest(3)
    top_channel = history.groupby("channel")["amount"].sum().idxmax() if not history.empty else "Web"

    segment = row.iloc[0]["segment_name"]
    recs_df = generate_recommendations(segmented, transactions, predictions)
    segment_rec = recs_df[recs_df["segment"] == segment].iloc[0]

    return {
        "customer_id": customer_id,
        "segment": segment,
        "recency_days": int(row.iloc[0]["recency"]),
        "lifetime_value": round(float(row.iloc[0]["monetary"]), 2),
        "purchase_probability": float(pred["purchase_probability"]),
        "risk_tier": str(pred["risk_tier"]),
        "top_categories": top_cats.round(2).to_dict(),
        "preferred_channel": top_channel,
        "recommended_action": segment_rec["marketing_action"],
        "recommended_categories": segment_rec["recommended_categories"],
    }
