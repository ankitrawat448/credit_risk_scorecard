# src/dashboard/app.py

import json
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import shap
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.config import (
    LGB_PATH, METRICS_PATH, PIPELINE_PATH, SCORECARD_PATH, IV_TABLE_PATH,
    SHAP_PLOT_PATH, proba_to_score, risk_band,
)

# ─────────────────────────────────────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Credit Risk Scorecard",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# Load artifacts (cached — loaded once per session)
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading models...")
def load_all():
    if not SCORECARD_PATH.exists():
        return None, None, None, None, None
    sc   = joblib.load(SCORECARD_PATH)
    lgb  = joblib.load(LGB_PATH)
    pipe = joblib.load(PIPELINE_PATH)
    metrics = json.loads(METRICS_PATH.read_text()) if METRICS_PATH.exists() else {}
    iv      = pd.read_csv(IV_TABLE_PATH) if IV_TABLE_PATH.exists() else pd.DataFrame()
    return sc, lgb, pipe, metrics, iv


sc_bundle, lgb_bundle, pipeline, metrics, iv_table = load_all()


# ─────────────────────────────────────────────────────────────────────────────
# Guard — models not trained yet
# ─────────────────────────────────────────────────────────────────────────────
if sc_bundle is None:
    st.error("❌ No trained models found.")
    st.code("python -m src.models.train", language="bash")
    st.stop()


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────
BAND_COLOR = {
    "Very Low Risk": "#2ecc71",
    "Low Risk":      "#27ae60",
    "Medium Risk":   "#f39c12",
    "High Risk":     "#e74c3c",
    "Very High Risk":"#922b21",
}


def gauge_chart(score: float, band: str) -> go.Figure:
    color = BAND_COLOR.get(band, "#888")
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=round(score),
        number={"font": {"size": 48, "color": color}},
        title={"text": f"<b>{band}</b>",
               "font": {"size": 18, "color": color}},
        gauge={
            "axis": {"range": [300, 850], "tickwidth": 1,
                     "tickvals": [300, 450, 560, 620, 680, 750, 850]},
            "bar": {"color": color, "thickness": 0.25},
            "bgcolor": "white",
            "steps": [
                {"range": [300, 560], "color": "#fadbd8"},
                {"range": [560, 620], "color": "#fdebd0"},
                {"range": [620, 680], "color": "#fef9e7"},
                {"range": [680, 750], "color": "#eafaf1"},
                {"range": [750, 850], "color": "#d5f5e3"},
            ],
            "threshold": {
                "line": {"color": color, "width": 5},
                "thickness": 0.85,
                "value": score,
            },
        },
    ))
    fig.update_layout(height=320, margin=dict(t=60, b=20, l=30, r=30),
                      paper_bgcolor="rgba(0,0,0,0)")
    return fig


def shap_waterfall_chart(shap_values: np.ndarray,
                         feature_names: list[str],
                         top_n: int = 5) -> plt.Figure:
    pairs = sorted(
        zip(feature_names, shap_values),
        key=lambda x: abs(x[1]),
        reverse=True,
    )[:top_n]

    labels = [f.replace("_woe", "").replace("_", " ").title() for f, _ in pairs]
    values = [v for _, v in pairs]
    colors = ["#e74c3c" if v > 0 else "#2ecc71" for v in values]

    fig, ax = plt.subplots(figsize=(7, 3.5))
    bars = ax.barh(labels[::-1], values[::-1], color=colors[::-1],
                   edgecolor="white", height=0.6)
    ax.axvline(0, color="#2c3e50", linewidth=1.0, linestyle="--", alpha=0.5)

    for bar, val in zip(bars, values[::-1]):
        ax.text(
            val + (0.002 if val >= 0 else -0.002),
            bar.get_y() + bar.get_height() / 2,
            f"{val:+.3f}",
            va="center",
            ha="left" if val >= 0 else "right",
            fontsize=9, color="#2c3e50",
        )

    ax.set_xlabel("SHAP value  (positive → higher default risk)", fontsize=9)
    ax.set_title("Top Decision Drivers", fontsize=11, fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# Sidebar — applicant inputs
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("💳 Credit Risk Scorecard")
    st.caption("WoE · Logistic Regression · LightGBM · SHAP")
    st.divider()
    st.header("👤 Applicant Details")

    age = st.slider("Age (years)", 18, 70, 35)
    income = st.number_input("Annual Income ($)", 10_000, 1_000_000,
                             150_000, step=5_000)
    credit_amount = st.number_input("Loan Amount ($)", 10_000, 2_000_000,
                                    300_000, step=10_000)
    annuity = st.number_input("Annual Annuity ($)", 1_000, 200_000,
                              25_000, step=1_000)
    years_employed = st.slider("Years Employed", 0, 40, 5)
    ext_source_2 = st.slider("External Credit Score 2", 0.0, 1.0, 0.55, 0.01)
    ext_source_3 = st.slider("External Credit Score 3", 0.0, 1.0, 0.60, 0.01)

    st.divider()
    gender          = st.selectbox("Gender", ["M", "F"])
    contract_type   = st.selectbox("Contract Type",
                                   ["Cash loans", "Revolving loans"])
    own_car         = st.selectbox("Owns a Car", ["Y", "N"])
    own_realty      = st.selectbox("Owns Property", ["Y", "N"])
    education       = st.selectbox("Education", [
        "Secondary / secondary special",
        "Higher education",
        "Incomplete higher",
        "Lower secondary",
        "Academic degree",
    ])
    family_status   = st.selectbox("Family Status", [
        "Single / not married", "Married", "Civil marriage",
        "Separated", "Widow",
    ])
    housing_type    = st.selectbox("Housing Type", [
        "House / apartment", "With parents", "Municipal apartment",
        "Rented apartment", "Office apartment", "Co-op apartment",
    ])
    organization    = st.selectbox("Organization Type", [
        "Business Entity Type 3", "Self-employed", "Government",
        "School", "Medicine", "Military", "Transport: type 3",
        "Construction", "Trade: type 7", "Other",
    ])

    st.divider()
    assess = st.button("🔍 Assess Credit Risk", type="primary",
                       use_container_width=True)


# ─────────────────────────────────────────────────────────────────────────────
# Main area — header and model metrics
# ─────────────────────────────────────────────────────────────────────────────
st.title("Credit Risk Scorecard Dashboard")

if metrics:
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("LR AUC-ROC",  metrics.get("logistic_regression", {}).get("auc_roc", "–"))
    m2.metric("LR AUC-PR",   metrics.get("logistic_regression", {}).get("auc_pr",  "–"))
    m3.metric("LGB AUC-ROC", metrics.get("lightgbm", {}).get("auc_roc", "–"))
    m4.metric("LGB AUC-PR",  metrics.get("lightgbm", {}).get("auc_pr",  "–"))
    st.divider()


# ─────────────────────────────────────────────────────────────────────────────
# Scoring logic — runs when button is clicked
# ─────────────────────────────────────────────────────────────────────────────
if assess:
    # Build raw applicant row — must match training feature names
    raw = {
        "AMT_INCOME_TOTAL":      income,
        "AMT_CREDIT":            credit_amount,
        "AMT_ANNUITY":           annuity,
        "AMT_GOODS_PRICE":       credit_amount * 0.9,
        "DAYS_BIRTH":            -age * 365,
        "DAYS_EMPLOYED":         -years_employed * 365,
        "EXT_SOURCE_2":          ext_source_2,
        "EXT_SOURCE_3":          ext_source_3,
        "CODE_GENDER":           gender,
        "NAME_CONTRACT_TYPE":    contract_type,
        "FLAG_OWN_CAR":          own_car,
        "FLAG_OWN_REALTY":       own_realty,
        "NAME_EDUCATION_TYPE":   education,
        "NAME_FAMILY_STATUS":    family_status,
        "NAME_HOUSING_TYPE":     housing_type,
        "ORGANIZATION_TYPE":     organization,
        # Derived ratios — useful features the model likely selected
        "CREDIT_INCOME_RATIO":   credit_amount / max(income, 1),
        "ANNUITY_INCOME_RATIO":  annuity / max(income, 1),
        "CREDIT_TERM":           annuity / max(credit_amount, 1),
    }
    row_df = pd.DataFrame([raw])

    with st.spinner("Scoring applicant..."):
        # WoE transform
        X_woe = pipeline.transform(row_df)

        # Align columns — fill any feature the model expects but raw input lacks
        expected = sc_bundle["feature_names"]
        for col in expected:
            if col not in X_woe.columns:
                X_woe[col] = 0.0
        X_woe = X_woe[expected]

        # ── LR Scorecard ──────────────────────────────────────────────────
        lr        = sc_bundle["model"]
        proba_lr  = float(lr.predict_proba(X_woe)[0, 1])
        score     = float(proba_to_score(np.array([proba_lr]))[0])
        band      = risk_band(score)

        # ── LightGBM ──────────────────────────────────────────────────────
        lgb_model = lgb_bundle["model"]
        proba_lgb = float(lgb_model.predict_proba(X_woe)[0, 1])

        # ── SHAP ──────────────────────────────────────────────────────────
        explainer  = lgb_bundle["explainer"]
        shap_vals  = explainer.shap_values(X_woe.values)
        if isinstance(shap_vals, list):
            shap_vals = shap_vals[1]
        shap_row   = shap_vals[0]

    # ── Layout ────────────────────────────────────────────────────────────────
    col_gauge, col_shap = st.columns([1, 1], gap="large")

    with col_gauge:
        st.plotly_chart(gauge_chart(score, band),
                        use_container_width=True)

        c1, c2 = st.columns(2)
        c1.metric("LR Default Probability",  f"{proba_lr:.2%}")
        c2.metric("LGB Default Probability", f"{proba_lgb:.2%}")

        # Risk summary card
        color = BAND_COLOR.get(band, "#888")
        st.markdown(
            f"""
            <div style="
                border-left: 6px solid {color};
                background: {color}18;
                padding: 14px 18px;
                border-radius: 6px;
                margin-top: 12px;
            ">
              <b style="font-size:16px;color:{color};">Decision: {band}</b><br>
              <span style="font-size:13px;color:#555;">
                Credit score <b>{score:.0f}</b> · 
                LR P(default) <b>{proba_lr:.1%}</b> · 
                LGB P(default) <b>{proba_lgb:.1%}</b>
              </span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_shap:
        st.subheader("Top 5 Decision Drivers (SHAP)")
        fig = shap_waterfall_chart(shap_row, expected, top_n=5)
        st.pyplot(fig, use_container_width=True)

        top5 = sorted(
            zip(expected, shap_row.tolist()),
            key=lambda x: abs(x[1]), reverse=True
        )[:5]
        df_top5 = pd.DataFrame([
            {
                "Feature":   f.replace("_woe", "").replace("_", " ").title(),
                "Impact":    round(v, 4),
                "Direction": "↑ Increases Risk" if v > 0 else "↓ Decreases Risk",
            }
            for f, v in top5
        ])
        st.dataframe(df_top5, hide_index=True, use_container_width=True)

    if not iv_table.empty:
        with st.expander("📊 Feature IV Table (all selected features)"):
            st.dataframe(
                iv_table.style.background_gradient(subset=["iv"], cmap="Greens"),
                use_container_width=True,
                height=300,
            )

else:
    st.info("👈 Fill in applicant details in the sidebar and click **Assess Credit Risk**.")

    from src.config import SHAP_PLOT_PATH
    if SHAP_PLOT_PATH.exists():
        st.subheader("Global Feature Importance (SHAP Summary)")
        st.image(str(SHAP_PLOT_PATH), use_column_width=True)