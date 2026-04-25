"""
app.py — Streamlit Dashboard
============================
Causal HR Attrition Analysis System
Run with:  streamlit run dashboard/app.py
"""

import sys
import os

# Allow imports from project root
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import json
import warnings
warnings.filterwarnings("ignore")

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ── Backend modules ────────────────────────────────────────────────────────────
from backend.preprocessing import load_data, preprocess_data, get_summary_stats
from backend.analysis import (
    plot_attrition_distribution,
    plot_correlation_heatmap,
    plot_income_vs_attrition,
    plot_jobsat_vs_attrition,
    plot_overtime_vs_attrition,
    plot_top_correlations,
)
from backend.causal_model import (
    visualize_dag,
    estimate_causal_effects,
    estimate_hte,
    plot_ate_chart,
    generate_insights,
    TREATMENT_VARS,
)

# ══════════════════════════════════════════════════════════════════════════════
# Page config
# ══════════════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="Causal HR Attrition Analysis",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Inject CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

:root {
    --bg:     #0f0f1a;
    --card:   #1a1a2e;
    --card2:  #16213e;
    --accent: #4cc9f0;
    --pink:   #f72585;
    --purple: #7209b7;
    --blue:   #4361ee;
    --text:   #e0e0e0;
    --muted:  #8888aa;
    --border: #333355;
}

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif !important;
    background-color: var(--bg) !important;
    color: var(--text) !important;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0d0d1f 0%, #1a1a2e 100%) !important;
    border-right: 1px solid var(--border);
}
section[data-testid="stSidebar"] .stMarkdown h2,
section[data-testid="stSidebar"] .stMarkdown h3 {
    color: var(--accent) !important;
}

/* Main content */
.main .block-container { padding: 1.5rem 2rem 4rem 2rem; }

/* Headers */
h1 { background: linear-gradient(90deg, var(--accent), var(--blue));
     -webkit-background-clip: text; -webkit-text-fill-color: transparent;
     font-size: 2.1rem !important; font-weight: 700 !important; }
h2 { color: var(--accent) !important; font-weight: 600 !important; }
h3 { color: var(--text) !important; font-weight: 500 !important; }

/* Metric cards */
[data-testid="metric-container"] {
    background: var(--card) !important;
    border: 1px solid var(--border) !important;
    border-radius: 12px !important;
    padding: 1rem !important;
    transition: transform 0.2s, box-shadow 0.2s;
}
[data-testid="metric-container"]:hover {
    transform: translateY(-3px);
    box-shadow: 0 8px 25px rgba(76,201,240,0.15);
}
[data-testid="stMetricValue"] { color: var(--accent) !important; font-weight: 700; }
[data-testid="stMetricLabel"] { color: var(--muted) !important; }

/* Tabs */
.stTabs [data-testid="stTabsContent"] { padding-top: 1rem; }
.stTabs [role="tab"] {
    background: var(--card2) !important;
    color: var(--muted) !important;
    border-radius: 8px 8px 0 0 !important;
    border: 1px solid var(--border) !important;
    font-weight: 500;
    transition: all 0.2s;
}
.stTabs [role="tab"][aria-selected="true"] {
    background: var(--card) !important;
    color: var(--accent) !important;
    border-bottom: 2px solid var(--accent) !important;
}

/* Buttons */
.stButton > button {
    background: linear-gradient(135deg, var(--blue), var(--purple)) !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    padding: 0.55rem 1.6rem !important;
    transition: all 0.25s;
}
.stButton > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 24px rgba(67,97,238,0.45) !important;
}

/* Dataframes */
[data-testid="stDataFrame"] {
    border-radius: 10px !important;
    border: 1px solid var(--border) !important;
    overflow: hidden;
}

/* Selectbox / Radio */
div[data-baseweb="select"] > div {
    background: var(--card) !important;
    border-color: var(--border) !important;
    color: var(--text) !important;
}

/* Info / Success / Warning boxes */
.stAlert { border-radius: 10px !important; }

/* Insight cards */
.insight-card {
    background: var(--card);
    border: 1px solid var(--border);
    border-left: 4px solid var(--accent);
    border-radius: 12px;
    padding: 1.1rem 1.4rem;
    margin-bottom: 1rem;
    transition: box-shadow 0.2s;
}
.insight-card:hover { box-shadow: 0 6px 22px rgba(76,201,240,0.15); }
.insight-card h4  { color: var(--accent); margin: 0 0 .3rem 0; font-size: 1rem; }
.insight-card p   { color: var(--text); margin: 0 0 .5rem 0; font-size: .93rem; }
.insight-rec {
    background: rgba(67,97,238,0.12);
    border-left: 3px solid var(--blue);
    border-radius: 6px;
    padding: .5rem .8rem;
    color: var(--muted);
    font-size: .88rem;
    margin-top: .4rem;
}

/* Dividers */
hr { border-color: var(--border) !important; margin: 1.5rem 0 !important; }

/* Spinner */
.stSpinner > div { border-top-color: var(--accent) !important; }
</style>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# Session state helpers
# ══════════════════════════════════════════════════════════════════════════════
def _load():
    if "df_raw" not in st.session_state:
        DATA_PATH = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "dataset", "HR-Employee-Attrition.csv"
        )
        st.session_state.df_raw = load_data(DATA_PATH)
        (st.session_state.df,
         st.session_state.num_cols,
         st.session_state.cat_cols,
         st.session_state.encoders) = preprocess_data(st.session_state.df_raw)
        st.session_state.stats = get_summary_stats(st.session_state.df)

_load()
df_raw  = st.session_state.df_raw
df      = st.session_state.df
stats   = st.session_state.stats

# ══════════════════════════════════════════════════════════════════════════════
# Sidebar
# ══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("## 🔬 Causal HR Analysis")
    st.markdown("---")

    st.markdown("### Dataset Info")
    st.metric("Total Employees", stats["shape"][0])
    st.metric("Features", stats["shape"][1])
    st.metric("Attrition Rate", f"{stats['attrition_rate']}%")
    st.markdown("---")

    st.markdown("### Filters")
    dept_options = ["All"] + sorted(df_raw["Department"].unique().tolist())
    selected_dept = st.selectbox("Department", dept_options, key="dept_filter")

    age_range = st.slider("Age Range", int(df_raw["Age"].min()),
                          int(df_raw["Age"].max()),
                          (int(df_raw["Age"].min()), int(df_raw["Age"].max())),
                          key="age_filter")
    st.markdown("---")
    st.markdown("### Analysis Options")
    run_hte = st.checkbox("Run Heterogeneous Treatment Effects (EconML)", value=False, key="run_hte")
    st.markdown("---")
    st.caption("📚 IBM HR Analytics Attrition Dataset  \n🛠 DoWhy · NetworkX · Seaborn")

# ── Apply sidebar filters ─────────────────────────────────────────────────────
df_filt_raw = df_raw.copy()
if selected_dept != "All":
    df_filt_raw = df_filt_raw[df_filt_raw["Department"] == selected_dept]
df_filt_raw = df_filt_raw[(df_filt_raw["Age"] >= age_range[0]) &
                           (df_filt_raw["Age"] <= age_range[1])]

df_filt, _, _, _ = preprocess_data(df_filt_raw)

# ══════════════════════════════════════════════════════════════════════════════
# Hero Header
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("# 🔬 Causal HR Attrition Analysis")
st.markdown(
    "<p style='color:#8888aa;font-size:1.05rem;margin-top:-0.3rem'>"
    "Identifying <strong style='color:#4cc9f0'>true causal drivers</strong> of employee attrition "
    "using <strong style='color:#f72585'>DoWhy</strong> · moving beyond correlation.</p>",
    unsafe_allow_html=True,
)

# Filter badge
if selected_dept != "All" or age_range != (int(df_raw["Age"].min()), int(df_raw["Age"].max())):
    st.info(
        f"🔎 Filtered view: **{selected_dept}** department · "
        f"Age **{age_range[0]}–{age_range[1]}** · "
        f"**{len(df_filt_raw)}** employees"
    )

# ─── Quick KPI Row ────────────────────────────────────────────────────────────
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("👥 Employees",     len(df_filt_raw))
k2.metric("📉 Attrition Rate", f"{df_filt_raw['Attrition'].map({'Yes':1,'No':0}).mean()*100:.1f}%")
k3.metric("💰 Avg Income",    f"${df_filt_raw['MonthlyIncome'].mean():,.0f}")
k4.metric("⏰ OT Workers",    f"{(df_filt_raw['OverTime']=='Yes').mean()*100:.1f}%")
k5.metric("📅 Avg Tenure",    f"{df_filt_raw['YearsAtCompany'].mean():.1f} yrs")

st.markdown("---")

# ══════════════════════════════════════════════════════════════════════════════
# Tabs
# ══════════════════════════════════════════════════════════════════════════════
tabs = st.tabs([
    "📊 Overview",
    "🔍 EDA",
    "🕸️ Causal Graph",
    "⚗️ Treatment Effects",
    "💡 Key Insights",
    "📋 Dataset",
])

# ─────────────────────────────────────────────────────────────────────────────
# TAB 1 — Overview
# ─────────────────────────────────────────────────────────────────────────────
with tabs[0]:
    st.markdown("## 📊 Dataset Overview")
    col1, col2 = st.columns([1.1, 1])

    with col1:
        st.markdown("### Attrition Distribution")
        fig_dist = plot_attrition_distribution(df_filt)
        st.pyplot(fig_dist, use_container_width=True)
        plt.close(fig_dist)

    with col2:
        st.markdown("### Quick Statistics")
        st.dataframe(
            df_filt_raw.describe().round(2).T[["mean", "std", "min", "max"]],
            use_container_width=True,
            height=370,
        )

    st.markdown("### Top Correlations with Attrition")
    fig_corr_top = plot_top_correlations(df_filt)
    st.pyplot(fig_corr_top, use_container_width=True)
    plt.close(fig_corr_top)

# ─────────────────────────────────────────────────────────────────────────────
# TAB 2 — EDA
# ─────────────────────────────────────────────────────────────────────────────
with tabs[1]:
    st.markdown("## 🔍 Exploratory Data Analysis")

    eda_plots = {
        "Monthly Income vs Attrition":    plot_income_vs_attrition,
        "Job Satisfaction vs Attrition":  plot_jobsat_vs_attrition,
        "OverTime vs Attrition":          plot_overtime_vs_attrition,
    }

    for title, fn in eda_plots.items():
        st.markdown(f"### {title}")
        fig = fn(df_filt)
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
        st.markdown("<br>", unsafe_allow_html=True)

    st.markdown("### Correlation Heatmap")
    with st.expander("Show Full Correlation Heatmap (all features)", expanded=False):
        fig_heat = plot_correlation_heatmap(df_filt)
        st.pyplot(fig_heat, use_container_width=True)
        plt.close(fig_heat)

# ─────────────────────────────────────────────────────────────────────────────
# TAB 3 — Causal Graph
# ─────────────────────────────────────────────────────────────────────────────
with tabs[2]:
    st.markdown("## 🕸️ Causal Graph (DAG)")
    st.markdown(
        "This **Directed Acyclic Graph (DAG)** encodes domain knowledge about "
        "causal relationships between HR features. It guides the identification strategy "
        "in DoWhy (backdoor criterion)."
    )

    col1, col2, col3 = st.columns(3)
    col1.markdown(
        "<div class='insight-card'><h4>🎯 Outcome</h4>"
        "<p>Attrition (binary)</p></div>", unsafe_allow_html=True
    )
    col2.markdown(
        "<div class='insight-card'><h4>💉 Treatments</h4>"
        "<p>OverTime · JobSatisfaction · WorkLifeBalance</p></div>", unsafe_allow_html=True
    )
    col3.markdown(
        "<div class='insight-card'><h4>🪢 Confounders</h4>"
        "<p>Age · JobLevel · YearsAtCompany · MonthlyIncome · Education</p></div>",
        unsafe_allow_html=True
    )

    fig_dag = visualize_dag()
    st.pyplot(fig_dag, use_container_width=True)
    plt.close(fig_dag)

    with st.expander("📐 Key Causal Pathways", expanded=False):
        st.markdown("""
| Pathway | Description |
|---------|-------------|
| **OverTime → Attrition** | Direct causal link — overtime increases quit risk |
| **OverTime → WorkLifeBalance → Attrition** | Mediated through work-life balance deterioration |
| **MonthlyIncome → JobSatisfaction → Attrition** | Income affects satisfaction which affects attrition |
| **YearsAtCompany → JobLevel → MonthlyIncome** | Tenure builds career progression |
| **Age → MonthlyIncome** | Seniority and experience premium |
| **Education → JobLevel** | Education enables career advancement |
""")

# ─────────────────────────────────────────────────────────────────────────────
# TAB 4 — Treatment Effects
# ─────────────────────────────────────────────────────────────────────────────
with tabs[3]:
    st.markdown("## ⚗️ Causal Treatment Effects")
    st.markdown(
        "Estimate the **Average Treatment Effect (ATE)** — how much "
        "changing a treatment variable causally changes attrition probability, "
        "holding confounders constant (backdoor adjustment)."
    )

    if st.button("🚀 Run Causal Analysis", key="run_causal"):
        with st.spinner("Running DoWhy causal inference … (may take ~30 s)"):
            results = estimate_causal_effects(df_filt)
            st.session_state.causal_results = results
            st.success("✅ Causal analysis complete!")

    if "causal_results" in st.session_state:
        results = st.session_state.causal_results

        # ATE chart
        fig_ate = plot_ate_chart(results)
        st.pyplot(fig_ate, use_container_width=True)
        plt.close(fig_ate)

        # Results table
        st.markdown("### Detailed Results")
        res_df = pd.DataFrame(results)
        display_cols = ["treatment", "method", "ate", "ate_pct", "refute_effect", "status"]
        disp = res_df[[c for c in display_cols if c in res_df.columns]].copy()
        disp.columns = ["Treatment", "Method", "ATE", "ATE (%)", "Refutation Effect", "Status"]
        st.dataframe(disp, use_container_width=True)

        # Per-treatment insight callout
        for r in results:
            ate = r.get("ate")
            if ate is None:
                continue
            sign = "🔴 increases" if ate > 0 else "🟢 decreases"
            st.info(
                f"**{r['treatment']}** causally **{sign.split()[1]}** "
                f"attrition by **{abs(r['ate_pct']):.3f}%** (ATE = {ate:+.5f}). "
                f"Method: _{r['method']}_."
            )

        # HTE section
        if run_hte:
            st.markdown("---")
            st.markdown("### 🧬 Heterogeneous Treatment Effects (EconML)")
            with st.spinner("Running EconML LinearDML …"):
                hte = estimate_hte(df_filt, treatment="OverTime")
            if hte is None:
                st.warning("EconML is not installed. Run `pip install econml` to enable HTE estimation.")
            elif "error" in hte:
                st.error(f"HTE estimation failed: {hte['error']}")
            else:
                c1, c2 = st.columns(2)
                c1.metric("Mean HTE (OverTime)", f"{hte['mean_effect']:+.5f}")
                c2.metric("Std HTE",             f"{hte['std_effect']:.5f}")
                st.markdown("**Top Feature Modifiers of OverTime Effect:**")
                st.dataframe(
                    pd.DataFrame(hte["top_modifiers"]).rename(
                        columns={"Feature": "Feature", "HTE_Coeff": "HTE Coefficient"}
                    ),
                    use_container_width=True,
                )
    else:
        st.info("👈 Click **Run Causal Analysis** above to start the causal inference engine.")

# ─────────────────────────────────────────────────────────────────────────────
# TAB 5 — Key Insights
# ─────────────────────────────────────────────────────────────────────────────
with tabs[4]:
    st.markdown("## 💡 Key Insights & HR Recommendations")

    if "causal_results" not in st.session_state:
        st.info("⚠️ Please run the causal analysis first (Treatment Effects tab).")
    else:
        insights = generate_insights(st.session_state.causal_results, df_filt)

        if not insights:
            st.warning("No valid insights generated — check causal results for errors.")
        else:
            for ins in insights:
                st.markdown(
                    f"""
<div class='insight-card'>
  <h4>{ins['icon']} {ins['driver']}</h4>
  <p>{ins['headline']}</p>
  <p style='color:#8888aa;font-size:.9rem'>{ins['detail']}</p>
  <div class='insight-rec'>💼 <strong>Recommendation:</strong> {ins['recommendation']}</div>
</div>
""",
                    unsafe_allow_html=True,
                )

        # Research context
        st.markdown("---")
        st.markdown("### 📖 Research Context")
        st.markdown("""
> **Research Gap Addressed:**  
> Most HR analytics studies compare ML predictive models. This prototype applies
> **causal inference** to distinguish correlation from causation, enabling HR teams
> to take *targeted interventions* rather than acting on spurious correlations.

| Approach | Method | Strength |
|----------|--------|----------|
| Traditional ML | XGBoost, Random Forest | Predictive accuracy |
| **This Prototype** | **DoWhy + Backdoor Criterion** | **Causal identification** |
| Extension | EconML LinearDML | Heterogeneous effects |
""")

        # Download insights as JSON
        if insights:
            ins_json = json.dumps(
                [{k: v for k, v in i.items() if k != "icon"} for i in insights],
                indent=2
            )
            st.download_button(
                label="📥 Download Insights as JSON",
                data=ins_json,
                file_name="causal_insights.json",
                mime="application/json",
            )

# ─────────────────────────────────────────────────────────────────────────────
# TAB 6 — Dataset
# ─────────────────────────────────────────────────────────────────────────────
with tabs[5]:
    st.markdown("## 📋 Dataset Preview")
    st.markdown(f"Showing **{len(df_filt_raw)}** rows · filters applied from sidebar.")

    search_col = st.selectbox("Filter by column value", ["— none —"] + df_filt_raw.columns.tolist())
    if search_col != "— none —":
        unique_vals = df_filt_raw[search_col].unique().tolist()
        sel_val = st.selectbox(f"Select {search_col} value", ["— all —"] + sorted([str(v) for v in unique_vals]))
        if sel_val != "— all —":
            df_show = df_filt_raw[df_filt_raw[search_col].astype(str) == sel_val]
        else:
            df_show = df_filt_raw
    else:
        df_show = df_filt_raw

    st.dataframe(df_show.reset_index(drop=True), use_container_width=True, height=420)
    st.caption(f"**{len(df_show)}** rows displayed")

    # Download filtered CSV
    csv = df_show.to_csv(index=False).encode()
    st.download_button(
        "📥 Download Filtered Dataset",
        data=csv,
        file_name="filtered_attrition.csv",
        mime="text/csv",
    )

# ─────────────────────────────────────────────────────────────────────────────
# Footer
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<p style='text-align:center;color:#555577;font-size:.85rem'>"
    "Causal HR Attrition Analysis · Built with Streamlit · DoWhy · NetworkX"
    "</p>",
    unsafe_allow_html=True,
)
