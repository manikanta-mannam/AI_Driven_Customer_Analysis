"""Plotly charts for the customer analytics dashboard."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


def revenue_over_time(df: pd.DataFrame) -> go.Figure:
    daily = (
        df.groupby(df["transaction_date"].dt.date)["amount"]
        .sum()
        .reset_index()
        .rename(columns={"transaction_date": "date", "amount": "revenue"})
    )
    fig = px.line(
        daily,
        x="date",
        y="revenue",
        title="Daily Revenue Trend",
        labels={"revenue": "Revenue ($)", "date": "Date"},
    )
    fig.update_layout(hovermode="x unified")
    return fig


def segment_distribution(segmented: pd.DataFrame) -> go.Figure:
    counts = segmented["segment_name"].value_counts().reset_index()
    counts.columns = ["segment", "customers"]
    fig = px.pie(
        counts,
        names="segment",
        values="customers",
        title="Customer Segment Distribution",
        hole=0.4,
    )
    return fig


def rfm_scatter(segmented: pd.DataFrame) -> go.Figure:
    fig = px.scatter(
        segmented,
        x="recency",
        y="monetary",
        color="segment_name",
        size="frequency",
        hover_data=["customer_id", "avg_order_value"],
        title="RFM Segmentation Map (Recency vs Monetary)",
        labels={"recency": "Recency (days)", "monetary": "Total Spend ($)"},
    )
    return fig


def revenue_by_category(df: pd.DataFrame) -> go.Figure:
    cat_rev = (
        df.groupby("product_category")["amount"]
        .sum()
        .sort_values(ascending=True)
        .reset_index()
    )
    fig = px.bar(
        cat_rev,
        x="amount",
        y="product_category",
        orientation="h",
        title="Revenue by Product Category",
        labels={"amount": "Revenue ($)", "product_category": "Category"},
    )
    return fig


def purchase_probability_histogram(predictions: pd.DataFrame) -> go.Figure:
    fig = px.histogram(
        predictions,
        x="purchase_probability",
        color="risk_tier",
        nbins=30,
        title="Purchase Probability Distribution",
        labels={"purchase_probability": "Predicted Purchase Probability"},
    )
    return fig


def segment_revenue_bar(segment_summary: pd.DataFrame) -> go.Figure:
    fig = px.bar(
        segment_summary,
        x="segment_name",
        y="total_revenue",
        color="segment_name",
        title="Total Revenue by Segment",
        labels={"total_revenue": "Revenue ($)", "segment_name": "Segment"},
    )
    return fig


def channel_performance(df: pd.DataFrame) -> go.Figure:
    channel = df.groupby("channel").agg(transactions=("transaction_id", "count"), revenue=("amount", "sum"))
    channel = channel.reset_index()
    fig = px.bar(
        channel,
        x="channel",
        y=["transactions", "revenue"],
        barmode="group",
        title="Channel Performance",
    )
    return fig


def churn_probability_histogram(churn_predictions: pd.DataFrame) -> go.Figure:
    fig = px.histogram(
        churn_predictions,
        x="churn_probability",
        color="churn_risk",
        nbins=30,
        title="Churn Probability Distribution",
        labels={"churn_probability": "Predicted Churn Probability"},
    )
    return fig


def churn_by_segment(churn_summary_df: pd.DataFrame) -> go.Figure:
    fig = px.bar(
        churn_summary_df,
        x="segment_name",
        y="avg_churn_probability",
        color="segment_name",
        title="Average Churn Risk by Segment",
        labels={"avg_churn_probability": "Avg Churn Probability", "segment_name": "Segment"},
    )
    return fig


def ab_conversion_comparison(ab_df: pd.DataFrame) -> go.Figure:
    agg = ab_df.groupby("variant")["converted"].mean().reset_index()
    agg.columns = ["variant", "conversion_rate"]
    fig = px.bar(
        agg,
        x="variant",
        y="conversion_rate",
        color="variant",
        title="A/B Test — Conversion Rate by Variant",
        labels={"conversion_rate": "Conversion Rate"},
        text_auto=".2%",
    )
    fig.update_layout(yaxis_tickformat=".1%")
    return fig


def ab_revenue_comparison(ab_df: pd.DataFrame) -> go.Figure:
    agg = ab_df.groupby("variant")["revenue"].mean().reset_index()
    agg.columns = ["variant", "revenue_per_user"]
    fig = px.bar(
        agg,
        x="variant",
        y="revenue_per_user",
        color="variant",
        title="A/B Test — Revenue per User by Variant",
        labels={"revenue_per_user": "Revenue per User ($)"},
        text_auto=".2f",
    )
    return fig
