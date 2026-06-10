"""Streamlit dashboard for AI-Driven Customer Analysis."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ab_testing import ab_test_summary_table, analyze_ab_test, ensure_ab_test_data, variant_aggregates
from src.churn import churn_summary, run_churn_analysis
from src.config import KAGGLE_NORMALIZED_PATH, KAGGLE_RAW_PATH
from src.dataset_loader import load_dataset
from src.preprocessing import build_customer_features, get_summary_statistics
from src.prediction import run_prediction
from src.recommendations import generate_recommendations, personalize_for_customer
from src.segmentation import run_segmentation, segment_summary
from src.visualization import (
    ab_conversion_comparison,
    ab_revenue_comparison,
    channel_performance,
    churn_by_segment,
    churn_probability_histogram,
    purchase_probability_histogram,
    revenue_by_category,
    revenue_over_time,
    rfm_scatter,
    segment_distribution,
    segment_revenue_bar,
)

st.set_page_config(
    page_title="AI Customer Analysis",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("AI-Driven Customer Analysis Platform")
st.caption(
    "Uncover customer segments, predict purchasing behavior, detect churn, analyze A/B tests, "
    "and personalize interactions with ML and interactive visualization."
)


@st.cache_data(show_spinner="Loading customer data...")
def load_data(source: str) -> pd.DataFrame:
    if source == "kaggle" and KAGGLE_NORMALIZED_PATH.exists():
        return load_dataset(KAGGLE_NORMALIZED_PATH)
    if source == "kaggle" and KAGGLE_RAW_PATH.exists():
        from src.dataset_loader import import_kaggle_online_retail

        return import_kaggle_online_retail()
    return load_dataset()


@st.cache_data(show_spinner="Running analytics pipeline...")
def run_analytics(df: pd.DataFrame):
    features = build_customer_features(df)
    segmented = run_segmentation(features)
    predictions, purchase_metrics = run_prediction(features)
    churn_predictions, churn_metrics = run_churn_analysis(df, features)
    churn_seg_summary = churn_summary(churn_predictions, segmented)
    recommendations = generate_recommendations(segmented, df, predictions)
    summary = segment_summary(segmented)
    stats = get_summary_statistics(df)
    data_source = df["data_source"].iloc[0] if "data_source" in df.columns else "synthetic"
    return (
        segmented,
        predictions,
        churn_predictions,
        churn_seg_summary,
        recommendations,
        summary,
        purchase_metrics,
        churn_metrics,
        stats,
        data_source,
    )


@st.cache_data(show_spinner="Loading A/B test data...")
def load_ab_data() -> pd.DataFrame:
    return ensure_ab_test_data()


with st.sidebar:
    st.header("Data Source")
    data_source_choice = st.selectbox(
        "Transaction dataset",
        ["Synthetic (demo)", "Kaggle Online Retail"],
        help="Place Kaggle CSV at data/online_retail_raw.csv",
    )
    source_key = "kaggle" if data_source_choice.startswith("Kaggle") else "synthetic"

    st.header("Navigation")
    page = st.radio(
        "Select view",
        [
            "Overview",
            "Customer Segments",
            "Purchase Prediction",
            "Churn Prediction",
            "A/B Test Analysis",
            "Personalization",
            "Customer Lookup",
        ],
    )

df = load_data(source_key)
(
    segmented,
    predictions,
    churn_predictions,
    churn_seg_summary,
    recommendations,
    seg_summary,
    purchase_metrics,
    churn_metrics,
    stats,
    active_source,
) = run_analytics(df)

with st.sidebar:
    st.divider()
    st.markdown("**Dataset**")
    st.write(f"Source: **{active_source}**")
    st.write(f"Customers: **{stats['total_customers']:,}**")
    st.write(f"Transactions: **{stats['total_transactions']:,}**")
    st.write(f"Revenue: **${stats['total_revenue']:,.2f}**")

if page == "Overview":
    st.subheader("Business Overview")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Customers", f"{stats['total_customers']:,}")
    c2.metric("Total Revenue", f"${stats['total_revenue']:,.0f}")
    c3.metric("Avg Order Value", f"${stats['avg_transaction_value']:.2f}")
    c4.metric("Top Channel", stats["top_channel"])

    col_a, col_b = st.columns(2)
    with col_a:
        st.plotly_chart(revenue_over_time(df), use_container_width=True)
    with col_b:
        st.plotly_chart(revenue_by_category(df), use_container_width=True)

    col_c, col_d = st.columns(2)
    with col_c:
        st.plotly_chart(channel_performance(df), use_container_width=True)
    with col_d:
        st.plotly_chart(segment_revenue_bar(seg_summary), use_container_width=True)

elif page == "Customer Segments":
    st.subheader("RFM + K-Means Segmentation")
    st.markdown(
        "Customers are clustered using **Recency, Frequency, and Monetary** features "
        "with K-Means to identify actionable segments."
    )

    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(segment_distribution(segmented), use_container_width=True)
    with col2:
        st.plotly_chart(rfm_scatter(segmented), use_container_width=True)

    st.dataframe(seg_summary, use_container_width=True, hide_index=True)

elif page == "Purchase Prediction":
    st.subheader("Purchase Likelihood Prediction")
    st.markdown(
        "A **Gradient Boosting** classifier predicts whether each customer is likely "
        "to purchase within the next 30 days."
    )

    m1, m2, m3 = st.columns(3)
    m1.metric("Model Accuracy", f"{purchase_metrics['accuracy']:.1%}")
    m2.metric("F1 Score", f"{purchase_metrics['f1']:.3f}")
    m3.metric("ROC-AUC", f"{purchase_metrics['roc_auc']:.3f}")

    st.plotly_chart(purchase_probability_histogram(predictions), use_container_width=True)

    low_intent = predictions[predictions["risk_tier"] == "Low"].sort_values(
        "purchase_probability"
    ).head(20)
    st.markdown("#### Customers with lowest purchase intent")
    st.dataframe(low_intent, use_container_width=True, hide_index=True)

elif page == "Churn Prediction":
    st.subheader("Customer Churn Prediction")
    st.markdown(
        f"Identifies customers unlikely to return within **{churn_metrics['threshold_days']} days** "
        "using behavioral RFM features and Gradient Boosting."
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Churn Rate", f"{churn_metrics['churn_rate']:.1%}")
    c2.metric("Model Accuracy", f"{churn_metrics['accuracy']:.1%}")
    c3.metric("F1 Score", f"{churn_metrics['f1']:.3f}")
    c4.metric("ROC-AUC", f"{churn_metrics['roc_auc']:.3f}")

    col_a, col_b = st.columns(2)
    with col_a:
        st.plotly_chart(churn_probability_histogram(churn_predictions), use_container_width=True)
    with col_b:
        st.plotly_chart(churn_by_segment(churn_seg_summary), use_container_width=True)

    st.markdown("#### Churn risk by segment")
    st.dataframe(churn_seg_summary, use_container_width=True, hide_index=True)

    high_churn = churn_predictions[churn_predictions["churn_risk"] == "High"].sort_values(
        "churn_probability", ascending=False
    ).head(25)
    st.markdown("#### High churn-risk customers")
    st.dataframe(high_churn, use_container_width=True, hide_index=True)

elif page == "A/B Test Analysis":
    st.subheader("Marketing A/B Test Analysis")
    st.markdown(
        "Statistical evaluation of campaign variants using **two-proportion z-tests** "
        "for conversion and **Welch's t-tests** for revenue per user."
    )

    ab_df = load_ab_data()
    confidence = st.slider("Confidence level", 0.90, 0.99, 0.95, 0.01)
    results = analyze_ab_test(ab_df, confidence_level=confidence)
    summary_table = ab_test_summary_table(results)

    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(ab_conversion_comparison(ab_df), use_container_width=True)
    with col2:
        st.plotly_chart(ab_revenue_comparison(ab_df), use_container_width=True)

    st.dataframe(summary_table, use_container_width=True, hide_index=True)
    st.dataframe(variant_aggregates(ab_df), use_container_width=True, hide_index=True)

    for key, result in results.items():
        icon = "✅" if result.significant else "⚠️"
        st.markdown(
            f"{icon} **{result.metric}** — lift **{result.lift_pct:+.2f}%**, "
            f"p-value **{result.p_value}** ({result.test_type})"
        )

elif page == "Personalization":
    st.subheader("Segment-Aware Marketing Recommendations")
    st.dataframe(recommendations, use_container_width=True, hide_index=True)

    for _, row in recommendations.iterrows():
        with st.expander(f"{row['segment']} — {row['customers']} customers"):
            st.write(f"**Action:** {row['marketing_action']}")
            st.write(f"**Categories:** {row['recommended_categories']}")
            st.write(f"**Channel:** {row['preferred_channel']}")
            st.write(f"**Avg purchase probability:** {row['avg_purchase_probability']:.1%}")

elif page == "Customer Lookup":
    st.subheader("Individual Customer Insights")
    customer_id = st.number_input(
        "Customer ID",
        min_value=int(segmented["customer_id"].min()),
        max_value=int(segmented["customer_id"].max()),
        value=int(segmented["customer_id"].iloc[0]),
    )

    if st.button("Get Insights", type="primary"):
        insight = personalize_for_customer(customer_id, segmented, df, predictions)
        churn_row = churn_predictions[churn_predictions["customer_id"] == customer_id]

        if "error" in insight:
            st.error(insight["error"])
        else:
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Segment", insight["segment"])
            c2.metric("Lifetime Value", f"${insight['lifetime_value']:,.2f}")
            c3.metric("Purchase Probability", f"{insight['purchase_probability']:.1%}")
            if not churn_row.empty:
                c4.metric("Churn Risk", f"{float(churn_row.iloc[0]['churn_probability']):.1%}")

            st.info(f"**Recommended action:** {insight['recommended_action']}")
            st.write(f"**Preferred channel:** {insight['preferred_channel']}")
            st.write(f"**Recommended categories:** {insight['recommended_categories']}")
            st.write("**Top purchased categories:**")
            st.json(insight["top_categories"])
