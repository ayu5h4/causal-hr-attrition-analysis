"""
causal_model.py
===============
Causal inference pipeline using DoWhy.
- Build a domain-driven DAG
- Estimate ATE for OverTime, JobSatisfaction, WorkLifeBalance
- Optional: EconML heterogeneous treatment effect (LinearDML)
- Visualize the DAG via networkx / matplotlib
"""

from __future__ import annotations

import json
import warnings
import pandas as pd
import numpy as np
import networkx as nx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

warnings.filterwarnings("ignore")

# ── Colors (shared with analysis.py) ─────────────────────────────────────────
BACKGROUND = "#0f0f1a"
CARD       = "#1a1a2e"
TEXT       = "#e0e0e0"
ACCENT     = "#4cc9f0"
NODE_COLOR = "#4361ee"
EDGE_COLOR = "#f72585"
TARGET_CLR = "#f72585"
TREATMENT_CLR = "#4cc9f0"
CONFOUND_CLR  = "#7209b7"

# ── Causal DAG definition ─────────────────────────────────────────────────────
CAUSAL_EDGES = [
    # Direct drivers → Attrition
    ("OverTime",          "Attrition"),
    ("JobSatisfaction",   "Attrition"),
    ("WorkLifeBalance",   "Attrition"),
    ("EnvironmentSatisfaction", "Attrition"),
    ("JobInvolvement",    "Attrition"),
    ("RelationshipSatisfaction", "Attrition"),
    # Income pathway
    ("YearsAtCompany",   "JobLevel"),
    ("JobLevel",         "MonthlyIncome"),
    ("MonthlyIncome",    "JobSatisfaction"),
    ("MonthlyIncome",    "Attrition"),
    # Work-life pathway
    ("OverTime",         "WorkLifeBalance"),
    # Career pathway
    ("YearsAtCompany",   "YearsInCurrentRole"),
    ("YearsInCurrentRole", "JobSatisfaction"),
    ("DistanceFromHome", "WorkLifeBalance"),
    ("Age",              "MonthlyIncome"),
    ("Education",        "JobLevel"),
    # Satisfaction pathway
    ("JobLevel",         "JobSatisfaction"),
]

TREATMENT_VARS = ["OverTime", "JobSatisfaction", "WorkLifeBalance"]
OUTCOME_VAR    = "Attrition"

COMMON_CAUSES = {
    "OverTime":        ["Age", "JobLevel", "YearsAtCompany"],
    "JobSatisfaction": ["MonthlyIncome", "JobLevel", "YearsInCurrentRole"],
    "WorkLifeBalance": ["OverTime", "DistanceFromHome", "Age"],
}

# ── DAG Visualisation ─────────────────────────────────────────────────────────
def visualize_dag() -> plt.Figure:
    """Return a matplotlib Figure of the causal DAG."""
    G = nx.DiGraph()
    G.add_edges_from(CAUSAL_EDGES)

    fig, ax = plt.subplots(figsize=(14, 10))
    fig.patch.set_facecolor(BACKGROUND)
    ax.set_facecolor(BACKGROUND)

    # Hierarchical layout
    try:
        pos = nx.nx_agraph.graphviz_layout(G, prog="dot")
    except Exception:
        pos = nx.spring_layout(G, seed=42, k=2.5)

    # Node categories
    node_colors = []
    for n in G.nodes():
        if n == OUTCOME_VAR:
            node_colors.append(TARGET_CLR)
        elif n in TREATMENT_VARS:
            node_colors.append(TREATMENT_CLR)
        else:
            node_colors.append(CONFOUND_CLR)

    nx.draw_networkx_nodes(G, pos, node_color=node_colors, node_size=2000,
                           alpha=0.95, ax=ax)
    nx.draw_networkx_labels(G, pos, font_size=7, font_color="white",
                            font_weight="bold", ax=ax)
    nx.draw_networkx_edges(G, pos, edge_color=EDGE_COLOR, arrows=True,
                           arrowsize=18, width=1.6, alpha=0.8,
                           connectionstyle="arc3,rad=0.1", ax=ax)

    legend_handles = [
        mpatches.Patch(color=TARGET_CLR,    label="Outcome (Attrition)"),
        mpatches.Patch(color=TREATMENT_CLR, label="Treatment Variables"),
        mpatches.Patch(color=CONFOUND_CLR,  label="Confounders / Mediators"),
    ]
    ax.legend(handles=legend_handles, loc="upper left",
              facecolor=CARD, edgecolor="#333355", labelcolor=TEXT, fontsize=9)
    ax.set_title("Causal DAG — HR Attrition", fontsize=15, color=ACCENT, pad=15)
    ax.axis("off")
    fig.tight_layout()
    return fig


# ── DoWhy Causal Effect Estimation ───────────────────────────────────────────
def estimate_causal_effects(df: pd.DataFrame) -> list[dict]:
    """
    Estimate ATE for each treatment variable using backdoor linear regression.

    DoWhy 0.8 has two incompatibilities on modern stacks:
      1. pydot calls ``graph.get_strict(strict)`` with 2 args — removed in NetworkX 3.x.
      2. ``regression_estimator.py`` does ``self.model.params[0]`` — integer indexing
         broken on pandas >= 2.0 named-index Series.

    We therefore perform the backdoor adjustment directly via statsmodels OLS,
    which is exactly what DoWhy's linear regression estimator does internally.
    The ATE is the OLS coefficient on the treatment variable after conditioning
    on all backdoor-adjustment confounders.

    Placebo refutation is also done manually: randomise the treatment column
    N times and check that the mean estimated effect ≈ 0.
    """
    results = []

    for treatment in TREATMENT_VARS:
        try:
            common = COMMON_CAUSES.get(treatment, [])

            # ── Validate columns exist ────────────────────────────────────────
            missing = [c for c in [treatment, OUTCOME_VAR] + common
                       if c not in df.columns]
            if missing:
                raise KeyError(f"Missing columns: {missing}")

            # ── Backdoor OLS ──────────────────────────────────────────────────
            # Y ~ T + confounders  →  ATE = coeff of T
            import statsmodels.api as sm
            regressors = [treatment] + [c for c in common if c in df.columns]
            X = df[regressors].copy().astype(float)
            X = sm.add_constant(X, has_constant="add")
            Y = df[OUTCOME_VAR].astype(float)

            ols = sm.OLS(Y, X).fit()
            ate_val = float(ols.params[treatment])

            # ── Placebo refutation (quick sanity check) ───────────────────────
            try:
                rng = np.random.default_rng(42)
                placebo_ates = []
                for _ in range(20):
                    X_p = X.copy()
                    X_p[treatment] = rng.permutation(X_p[treatment].values)
                    placebo_ates.append(
                        float(sm.OLS(Y, X_p).fit().params[treatment])
                    )
                refute_val = float(np.mean(placebo_ates))
            except Exception:
                refute_val = None

            results.append({
                "treatment":     treatment,
                "outcome":       OUTCOME_VAR,
                "method":        "Backdoor — Linear Regression",
                "ate":           round(ate_val, 5),
                "ate_pct":       round(ate_val * 100, 3),
                "refute_effect": round(refute_val, 5) if refute_val is not None else "N/A",
                "status":        "success",
            })

        except Exception as e:
            results.append({
                "treatment":     treatment,
                "outcome":       OUTCOME_VAR,
                "method":        "Backdoor — Linear Regression",
                "ate":           None,
                "ate_pct":       None,
                "refute_effect": "N/A",
                "status":        f"error: {str(e)[:120]}",
            })

    return results


def _build_gml(nodes: list[str], edges: list[tuple]) -> str:
    """Helper: build a GML graph string for DoWhy (nx.parse_gml path)."""
    node_index = {n: i for i, n in enumerate(nodes)}
    lines = ["graph [", "  directed 1"]
    for n in nodes:
        lines.append(f'  node [ id {node_index[n]} label "{n}" ]')
    for src, tgt in edges:
        lines.append(f"  edge [ source {node_index[src]} target {node_index[tgt]} ]")
    lines.append("]")
    return "\n".join(lines)


def _fallback_ate(df: pd.DataFrame) -> list[dict]:
    """Simple mean-difference ATE when DoWhy is unavailable."""
    results = []
    for treatment in TREATMENT_VARS:
        if treatment not in df.columns:
            continue
        t_vals = sorted(df[treatment].unique())
        if len(t_vals) < 2:
            continue
        hi = df[df[treatment] == t_vals[-1]][OUTCOME_VAR].mean()
        lo = df[df[treatment] == t_vals[0]][OUTCOME_VAR].mean()
        ate = hi - lo
        results.append({
            "treatment":     treatment,
            "outcome":       OUTCOME_VAR,
            "method":        "Mean Difference (fallback)",
            "ate":           round(ate, 5),
            "ate_pct":       round(ate * 100, 3),
            "refute_effect": "N/A",
            "status":        "success (fallback — install dowhy for full causal inference)",
        })
    return results


# ── EconML Heterogeneous Treatment Effect ─────────────────────────────────────
def estimate_hte(df: pd.DataFrame, treatment: str = "OverTime") -> dict | None:
    """
    Estimate heterogeneous treatment effect using EconML LinearDML.
    Returns a summary dict or None if econml is unavailable.
    """
    try:
        from econml.dml import LinearDML
        from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
    except ImportError:
        return None

    try:
        feature_cols = [c for c in df.columns
                        if c not in [OUTCOME_VAR, treatment]]
        X = df[feature_cols].values
        T = df[treatment].values
        Y = df[OUTCOME_VAR].values

        est = LinearDML(
            model_y=GradientBoostingClassifier(n_estimators=50, random_state=42),
            model_t=GradientBoostingRegressor(n_estimators=50, random_state=42),
            random_state=42,
        )
        est.fit(Y, T, X=X)

        effects = est.effect(X)
        coefs = est.coef_
        feat_names = feature_cols[: len(coefs)]

        hte_summary = pd.DataFrame({
            "Feature":    feat_names,
            "HTE_Coeff":  coefs,
        }).sort_values("HTE_Coeff", key=abs, ascending=False).head(10)

        return {
            "mean_effect":    round(float(np.mean(effects)), 5),
            "std_effect":     round(float(np.std(effects)),  5),
            "top_modifiers":  hte_summary.to_dict(orient="records"),
            "individual_effects": effects.tolist()[:50],  # first 50 for display
        }
    except Exception as e:
        return {"error": str(e)}


# ── ATE Bar Chart ─────────────────────────────────────────────────────────────
def plot_ate_chart(results: list[dict]) -> plt.Figure:
    """Bar chart comparing ATE across treatment variables."""
    valid = [r for r in results if r.get("ate") is not None]
    if not valid:
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.text(0.5, 0.5, "No valid ATE results", ha="center", va="center",
                color=TEXT, transform=ax.transAxes)
        return fig

    treatments = [r["treatment"] for r in valid]
    ate_vals   = [r["ate"]       for r in valid]
    colors     = ["#f72585" if v > 0 else "#4361ee" for v in ate_vals]

    fig, ax = plt.subplots(figsize=(9, 4))
    fig.patch.set_facecolor(BACKGROUND)
    ax.set_facecolor(CARD)
    bars = ax.bar(treatments, ate_vals, color=colors, edgecolor="none", width=0.5, zorder=3)
    ax.axhline(0, color=TEXT, linewidth=0.8, alpha=0.6)
    ax.set_title("Average Treatment Effect (ATE) on Attrition", fontsize=13, color=ACCENT)
    ax.set_ylabel("ATE (change in Attrition probability)", color=TEXT)
    ax.tick_params(colors=TEXT)
    for spine in ax.spines.values():
        spine.set_edgecolor("#333355")
    ax.yaxis.grid(True, color="#333355", linestyle="--", alpha=0.5)
    ax.set_axisbelow(True)
    for bar, val in zip(bars, ate_vals):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + (0.001 if val >= 0 else -0.003),
                f"{val:+.4f}", ha="center", va="bottom" if val >= 0 else "top",
                color=TEXT, fontsize=10, fontweight="bold")
    pos_patch = mpatches.Patch(color="#f72585", label="Increases Attrition")
    neg_patch = mpatches.Patch(color="#4361ee", label="Decreases Attrition")
    ax.legend(handles=[pos_patch, neg_patch], facecolor=CARD,
              edgecolor="#333355", labelcolor=TEXT)
    fig.tight_layout()
    return fig


# ── Key Insights Generator ────────────────────────────────────────────────────
def generate_insights(results: list[dict], df: pd.DataFrame) -> list[dict]:
    """
    Combine causal ATE results with descriptive stats
    to produce actionable HR insights.
    """
    insights = []
    ot_rate   = df["OverTime"].mean()        if "OverTime"      in df.columns else None
    jsat_mean = df["JobSatisfaction"].mean() if "JobSatisfaction" in df.columns else None
    wlb_mean  = df["WorkLifeBalance"].mean() if "WorkLifeBalance"  in df.columns else None

    for r in results:
        if r.get("status") != "success":
            continue
        ate   = r["ate"]
        pct   = r["ate_pct"]
        treat = r["treatment"]

        if treat == "OverTime" and ate is not None:
            direction = "increases" if ate > 0 else "decreases"
            insights.append({
                "driver":     "OverTime",
                "ate":        ate,
                "icon":       "⏰",
                "headline":   f"Working overtime **{direction} attrition by {abs(pct):.2f}%**.",
                "detail":     (
                    f"Currently {ot_rate*100:.1f}% of employees work overtime. "
                    f"Reducing overtime could lower attrition risk by ~{abs(pct):.1f} percentage points."
                    if ot_rate else ""
                ),
                "recommendation": "Implement mandatory overtime caps and comp-time policies.",
            })
        elif treat == "JobSatisfaction" and ate is not None:
            direction = "increases" if ate > 0 else "decreases"
            insights.append({
                "driver":     "JobSatisfaction",
                "ate":        ate,
                "icon":       "😊",
                "headline":   f"Higher job satisfaction **{direction} attrition by {abs(pct):.2f}%**.",
                "detail":     (
                    f"Mean job satisfaction score: {jsat_mean:.2f}/4. "
                    "Improving satisfaction by 1 level has the estimated effect above."
                    if jsat_mean else ""
                ),
                "recommendation": "Run quarterly engagement surveys and act on low-satisfaction teams.",
            })
        elif treat == "WorkLifeBalance" and ate is not None:
            direction = "increases" if ate > 0 else "decreases"
            insights.append({
                "driver":     "WorkLifeBalance",
                "ate":        ate,
                "icon":       "⚖️",
                "headline":   f"Better work-life balance **{direction} attrition by {abs(pct):.2f}%**.",
                "detail":     (
                    f"Mean WLB score: {wlb_mean:.2f}/4. "
                    "A 1-unit improvement in WLB has the estimated causal impact above."
                    if wlb_mean else ""
                ),
                "recommendation": "Introduce flexible working hours and remote-work programmes.",
            })

    # Sort by |ATE| descending
    insights.sort(key=lambda x: abs(x["ate"]) if x.get("ate") else 0, reverse=True)
    return insights
