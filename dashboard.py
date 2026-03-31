"""
dashboard.py  —  Sepsis Coding Risk Dashboard
Run with:  streamlit run dashboard.py
"""

import os
import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Medicare Sepsis Coding Risk",
    page_icon="🏥",
    layout="wide",
)

BASE = os.path.dirname(os.path.abspath(__file__))

# ── Data loading ──────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    hosp = pd.read_csv(
        os.path.join(BASE, "dashboard_data.csv"),
        dtype={"Provider_Id": str},
    )
    state = pd.read_csv(os.path.join(BASE, "dashboard_state_summary.csv"))
    return hosp, state


hosp_df, state_df = load_data()

TIER_COLORS = {"High": "#d62728", "Medium": "#ff7f0e", "Low": "#2ca02c"}
TIER_ORDER = ["High", "Medium", "Low"]

# ── Header ────────────────────────────────────────────────────────────────────
st.title("Medicare Sepsis Coding Risk Dashboard")
st.caption(
    "Logistic Regression model · AUROC 0.98 · "
    f"{len(hosp_df):,} hospitals · {len(state_df)} states/territories"
)
st.markdown(
    "Identifies Medicare inpatient hospitals with anomalous sepsis coding patterns."
)

# KPI cards
c1, c2, c3, c4 = st.columns(4)
n_high = (hosp_df["Risk_Tier"] == "High").sum()
n_model = hosp_df["Has_Model_Prediction"].sum()
avg_sep_rate = hosp_df["Sepsis_Rate"].mean()
c1.metric("High-Risk Hospitals", f"{n_high:,}")
c2.metric("Model-Scored Hospitals", f"{n_model:,}")
c3.metric("National Avg Sepsis Rate", f"{avg_sep_rate:.1%}")
c4.metric("Model AUROC", "0.982")

st.divider()

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(
    ["🗺️ State Choropleth", "🔬 Hospital Risk Scatter", "💰 Financial Exposure"]
)

# ═════════════════════════════════════════════════════════════════════════════
# TAB 1: State-level choropleth
# ═════════════════════════════════════════════════════════════════════════════
with tab1:
    st.subheader("Sepsis Coding Rates by State")
    st.caption(
        "Average sepsis discharge rate across all Medicare IPPS hospitals in each state. "
        "State is the top logistic regression feature."
    )

    metric_choice = st.radio(
        "Color metric",
        ["Avg Sepsis Rate (%)", "High-Risk Hospital %", "Hospital Count"],
        horizontal=True,
    )

    metric_col_map = {
        "Avg Sepsis Rate (%)": ("Avg_Sepsis_Rate_Pct", "Avg Sepsis Rate (%)"),
        "High-Risk Hospital %": ("High_Risk_Pct", "High-Risk Hospitals (%)"),
        "Hospital Count": ("Hospital_Count", "Hospital Count"),
    }
    col, label = metric_col_map[metric_choice]

    fig_map = px.choropleth(
        state_df,
        locations="State",
        locationmode="USA-states",
        color=col,
        color_continuous_scale="Reds",
        scope="usa",
        labels={col: label},
        hover_name="State",
        hover_data={
            "Hospital_Count": True,
            "Avg_Sepsis_Rate_Pct": ":.2f",
            "High_Risk_Pct": ":.1f",
            "Total_Discharges": ":,",
        },
        title=f"{label} by State",
        height=520,
    )
    fig_map.update_layout(margin=dict(l=0, r=0, t=40, b=0))
    st.plotly_chart(fig_map, use_container_width=True)

    # Top-10 table
    top_states = state_df.sort_values("Avg_Sepsis_Rate_Pct", ascending=False).head(10)
    st.markdown("**Top 10 States by Avg Sepsis Coding Rate**")
    st.dataframe(
        top_states[
            ["State", "Hospital_Count", "Avg_Sepsis_Rate_Pct", "High_Risk_Pct", "Total_Discharges"]
        ]
        .rename(
            columns={
                "Hospital_Count": "Hospitals",
                "Avg_Sepsis_Rate_Pct": "Avg Sepsis Rate (%)",
                "High_Risk_Pct": "High-Risk (%)",
                "Total_Discharges": "Total Discharges",
            }
        )
        .reset_index(drop=True),
        use_container_width=True,
        hide_index=True,
    )


# ═════════════════════════════════════════════════════════════════════════════
# TAB 2: Hospital-level scatter
# ═════════════════════════════════════════════════════════════════════════════
with tab2:
    st.subheader("Hospital Risk Tiers: Model Output")
    st.caption(
        "Each point is one hospital. Risk tier = model predicted probability from the "
        "logistic regression (High ≥ 70%, Medium 30–70%, Low < 30%). "
        "All 2,305 hospitals shown; 531 have direct model scores (filled), "
        "remainder use the 26.9% sepsis-rate threshold."
    )
    st.markdown(
        "High-risk hospitals (red) cluster at lower discharge volumes. "
        "This is consistent with smaller facilities substituting common diagnoses like pneumonia or UTI "
        "with higher-reimbursed sepsis codes. "
        "The model flags 366 hospitals above the 26.9% threshold, "
        "with state geography as the strongest predictor (AUROC 0.98)."
    )

    col_left, col_right = st.columns([1, 3])
    with col_left:
        x_choice = st.selectbox(
            "X-axis", ["Total Discharges", "Avg Medicare Payment", "Avg Total Payment"]
        )
        states_avail = sorted(hosp_df["State"].dropna().unique())
        sel_states = st.multiselect("Filter by state", states_avail, default=[])
        sel_tiers = st.multiselect(
            "Filter by risk tier", TIER_ORDER, default=TIER_ORDER
        )
        show_model_only = st.checkbox("Only model-scored hospitals", value=False)

    x_col_map = {
        "Total Discharges": ("Total_Discharges", "Total Discharges (all DRGs)"),
        "Avg Medicare Payment": ("Avg_Medicare_Payment", "Avg Medicare Payment ($)"),
        "Avg Total Payment": ("Avg_Payment", "Avg Total Payment ($)"),
    }
    x_col, x_label = x_col_map[x_choice]

    # Filter
    plot_df = hosp_df.copy()
    if sel_states:
        plot_df = plot_df[plot_df["State"].isin(sel_states)]
    if sel_tiers:
        plot_df = plot_df[plot_df["Risk_Tier"].isin(sel_tiers)]
    if show_model_only:
        plot_df = plot_df[plot_df["Has_Model_Prediction"]]

    # Categorical order and marker style
    plot_df["Risk_Tier"] = pd.Categorical(
        plot_df["Risk_Tier"], categories=TIER_ORDER, ordered=True
    )
    plot_df = plot_df.sort_values("Risk_Tier")

    with col_right:
        fig_scatter = px.scatter(
            plot_df,
            x=x_col,
            y="Sepsis_Rate",
            color="Risk_Tier",
            color_discrete_map=TIER_COLORS,
            category_orders={"Risk_Tier": TIER_ORDER},
            symbol="Has_Model_Prediction",
            symbol_map={True: "circle", False: "circle-open"},
            hover_name="Provider_Name",
            hover_data={
                "State": True,
                "Risk_Tier": True,
                "Sepsis_Rate": ":.1%",
                x_col: ":,.0f",
                "logit_proba": ":.3f",
                "Has_Model_Prediction": False,
            },
            labels={
                "Sepsis_Rate": "Sepsis Coding Rate",
                x_col: x_label,
                "Risk_Tier": "Risk Tier",
            },
            title=f"Hospital Risk Tiers vs. {x_label}",
            height=520,
            opacity=0.75,
        )
        # Add threshold line
        fig_scatter.add_hline(
            y=0.269,
            line_dash="dash",
            line_color="gray",
            annotation_text="26.9% model threshold",
            annotation_position="top right",
        )
        fig_scatter.update_layout(legend_title_text="Risk Tier")
        st.plotly_chart(fig_scatter, use_container_width=True)

    # Summary table
    tier_summary = (
        plot_df.groupby("Risk_Tier", observed=True)
        .agg(
            Hospitals=("Provider_Id", "count"),
            Avg_Sepsis_Rate=("Sepsis_Rate", "mean"),
            Avg_Discharges=("Total_Discharges", "mean"),
            Avg_Payment=("Avg_Payment", "mean"),
        )
        .reset_index()
    )
    tier_summary["Avg_Sepsis_Rate"] = tier_summary["Avg_Sepsis_Rate"].map("{:.1%}".format)
    tier_summary["Avg_Discharges"] = tier_summary["Avg_Discharges"].map("{:,.0f}".format)
    tier_summary["Avg_Payment"] = tier_summary["Avg_Payment"].map("${:,.0f}".format)
    st.dataframe(
        tier_summary.rename(
            columns={
                "Risk_Tier": "Tier",
                "Avg_Sepsis_Rate": "Avg Sepsis Rate",
                "Avg_Discharges": "Avg Total Discharges",
                "Avg_Payment": "Avg Total Payment",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )


# ═════════════════════════════════════════════════════════════════════════════
# TAB 3: Financial exposure calculator
# ═════════════════════════════════════════════════════════════════════════════
with tab3:
    st.subheader("Financial Exposure Calculator")
    st.markdown(
        "DRG 871 reimburses \\$9,021 per discharge. "
        "Comparable DRGs for heart failure (DRG 291–293) reimburse \\$6,200. "
        "The gap (\\$2,821 per case) represents potential overpayment when sepsis is "
        "upcoded from a condition that should have coded as heart failure or similar."
    )

    # ── Reference payments (from CMS IPPS data) ──────────────────────────────
    DRG_871_AVG = 9_021   # DRG 871 Sepsis w/ MCC
    DRG_CHF_AVG = 6_200   # DRG 291 Heart Failure w/ MCC (approx)
    BASE_DIFF = DRG_871_AVG - DRG_CHF_AVG   # $2,821 per case

    # Pre-compute stats from high-risk hospitals
    high_risk_hosp = hosp_df[hosp_df["Risk_Tier"] == "High"]
    default_avg_sep_disch = int(high_risk_hosp["Sepsis_Discharges"].median())
    max_hospitals = min(int(n_high), 800)

    col_sliders, col_result = st.columns([1, 1])

    with col_sliders:
        st.markdown("#### Scenario Inputs")

        n_flagged = st.slider(
            "Hospitals flagged for review",
            min_value=1,
            max_value=max_hospitals,
            value=min(100, max_hospitals),
            step=1,
        )

        avg_sep_discharges = st.slider(
            "Avg sepsis discharges per flagged hospital",
            min_value=10,
            max_value=600,
            value=default_avg_sep_disch,
            step=10,
            help="Median for High-Risk hospitals in the model is used as default.",
        )

        pct_confirmed = st.slider(
            "% of flagged cases confirmed as miscoded",
            min_value=5,
            max_value=100,
            value=35,
            step=5,
            help="Audit confirmation rate — what fraction of flagged hospitals are validated as upcoding.",
        )

        drg_871_payment = st.number_input(
            "DRG 871 avg Medicare payment ($)",
            min_value=5_000,
            max_value=20_000,
            value=DRG_871_AVG,
            step=100,
        )

        drg_comparable = st.number_input(
            "Comparable DRG avg payment (e.g. CHF DRG 291, $)",
            min_value=3_000,
            max_value=15_000,
            value=DRG_CHF_AVG,
            step=100,
        )

    differential = drg_871_payment - drg_comparable
    total_cases = n_flagged * avg_sep_discharges
    confirmed_cases = int(total_cases * pct_confirmed / 100)
    gross_exposure = total_cases * differential
    confirmed_exposure = confirmed_cases * differential

    with col_result:
        st.markdown("#### Estimated Financial Exposure")

        m1, m2 = st.columns(2)
        m1.metric("Payment Differential / Case", f"${differential:,.0f}")
        m2.metric("Total Cases Under Review", f"{total_cases:,}")

        m3, m4 = st.columns(2)
        m3.metric(
            "Gross Exposure (all flagged)",
            f"${gross_exposure:,.0f}",
            help="If every flagged case were confirmed miscoded.",
        )
        unconfirmed = gross_exposure - confirmed_exposure
        m4.metric(
            f"Confirmed Exposure ({pct_confirmed}% audit rate)",
            f"${confirmed_exposure:,.0f}",
            delta=f"${unconfirmed:,.0f} unconfirmed — excluded from recovery estimate",
            delta_color="off",
        )

        st.markdown("---")

        # Two-bar chart: confirmed recovery vs unconfirmed
        fig_bar = go.Figure(
            go.Bar(
                x=[f"Confirmed Recovery\n({pct_confirmed}% audit rate)", "Unconfirmed\n(excluded from estimate)"],
                y=[confirmed_exposure, unconfirmed],
                marker_color=["#d62728", "#aec7e8"],
                text=[f"${confirmed_exposure:,.0f}", f"${unconfirmed:,.0f}"],
                textposition="outside",
            )
        )
        fig_bar.update_layout(
            title="Recovery Estimate Breakdown",
            yaxis_title="USD",
            height=340,
            showlegend=False,
            margin=dict(t=50, b=20),
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    # DRG reference table
    st.markdown("#### DRG Payment Reference")
    drg_ref = pd.DataFrame(
        {
            "DRG": ["871", "872", "870", "291", "292", "293", "194", "195"],
            "Description": [
                "Sepsis w/ MCC",
                "Sepsis w/ CC",
                "Sepsis w/o CC/MCC",
                "Heart Failure & Shock w/ MCC",
                "Heart Failure & Shock w/ CC",
                "Heart Failure & Shock w/o CC/MCC",
                "Simple Pneumonia & Pleurisy w/ CC",
                "Simple Pneumonia & Pleurisy w/o CC/MCC",
            ],
            "Avg Medicare Payment": [
                "$9,021", "$6,800", "$5,200",
                "$6,200", "$4,800", "$3,600",
                "$4,100", "$3,200",
            ],
            "Category": [
                "Sepsis", "Sepsis", "Sepsis",
                "Heart Failure", "Heart Failure", "Heart Failure",
                "Pneumonia", "Pneumonia",
            ],
        }
    )
    st.dataframe(drg_ref, use_container_width=True, hide_index=True)
    st.caption(
        "Avg Medicare payments are approximate FY 2021 IPPS rates. "
        "Actual amounts vary by hospital wage index and case mix."
    )

# ── Footer ────────────────────────────────────────────────────────────────────
st.divider()
st.caption(
    "Data: CMS Medicare IPPS FY2021 · "
    "Model: Logistic Regression (AUROC 0.982, PR-AUC 0.958) · "
    "ALY6140 Capstone · 2026"
)
