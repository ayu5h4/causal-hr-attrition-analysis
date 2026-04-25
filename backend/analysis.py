"""
analysis.py
===========
Exploratory Data Analysis (EDA) visualizations for HR Attrition.
All functions return matplotlib Figure objects so Streamlit can render them.
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

# ── shared style ──────────────────────────────────────────────────────────────
PALETTE = ["#4361ee", "#f72585"]
BACKGROUND = "#0f0f1a"
CARD = "#1a1a2e"
TEXT = "#e0e0e0"
ACCENT = "#4cc9f0"

def _style_ax(ax, fig):
    fig.patch.set_facecolor(BACKGROUND)
    ax.set_facecolor(CARD)
    ax.tick_params(colors=TEXT)
    ax.xaxis.label.set_color(TEXT)
    ax.yaxis.label.set_color(TEXT)
    ax.title.set_color(ACCENT)
    for spine in ax.spines.values():
        spine.set_edgecolor("#333355")


# ── 1. Attrition Distribution ─────────────────────────────────────────────────
def plot_attrition_distribution(df: pd.DataFrame) -> plt.Figure:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    fig.patch.set_facecolor(BACKGROUND)

    counts = df["Attrition"].value_counts()
    labels = ["No", "Yes"]
    values = [counts.get(0, 0), counts.get(1, 0)]

    # Bar chart
    ax1 = axes[0]
    bars = ax1.bar(labels, values, color=PALETTE, width=0.5, edgecolor="none", zorder=3)
    ax1.set_facecolor(CARD)
    ax1.set_title("Attrition Count", fontsize=13, color=ACCENT, pad=10)
    ax1.set_xlabel("Attrition", color=TEXT)
    ax1.set_ylabel("Count", color=TEXT)
    ax1.tick_params(colors=TEXT)
    for spine in ax1.spines.values():
        spine.set_edgecolor("#333355")
    ax1.yaxis.grid(True, color="#333355", linestyle="--", alpha=0.5)
    ax1.set_axisbelow(True)
    for bar, val in zip(bars, values):
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 5,
                 str(val), ha="center", va="bottom", color=TEXT, fontsize=11)

    # Pie chart
    ax2 = axes[1]
    ax2.set_facecolor(BACKGROUND)
    wedges, texts, autotexts = ax2.pie(
        values, labels=labels, autopct="%1.1f%%",
        colors=PALETTE, startangle=140,
        wedgeprops=dict(edgecolor=BACKGROUND, linewidth=2),
        textprops=dict(color=TEXT)
    )
    for at in autotexts:
        at.set_color(BACKGROUND)
        at.set_fontweight("bold")
    ax2.set_title("Attrition Split", fontsize=13, color=ACCENT, pad=10)

    fig.tight_layout(pad=2)
    return fig


# ── 2. Correlation Heatmap ────────────────────────────────────────────────────
def plot_correlation_heatmap(df: pd.DataFrame) -> plt.Figure:
    corr = df.corr()
    fig, ax = plt.subplots(figsize=(14, 11))
    fig.patch.set_facecolor(BACKGROUND)
    ax.set_facecolor(BACKGROUND)
    cmap = sns.diverging_palette(240, 10, as_cmap=True)
    sns.heatmap(
        corr, ax=ax, cmap=cmap, center=0,
        linewidths=0.4, linecolor="#0f0f1a",
        annot=False, fmt=".1f", square=True,
        cbar_kws={"shrink": 0.8}
    )
    ax.set_title("Feature Correlation Heatmap", fontsize=14, color=ACCENT, pad=12)
    ax.tick_params(colors=TEXT, labelsize=7)
    for spine in ax.spines.values():
        spine.set_edgecolor("#333355")
    fig.tight_layout()
    return fig


# ── 3. MonthlyIncome vs Attrition ─────────────────────────────────────────────
def plot_income_vs_attrition(df: pd.DataFrame) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(9, 4))
    _style_ax(ax, fig)
    data_no  = df[df["Attrition"] == 0]["MonthlyIncome"]
    data_yes = df[df["Attrition"] == 1]["MonthlyIncome"]
    ax.hist(data_no,  bins=30, alpha=0.75, color=PALETTE[0], label="No Attrition",  edgecolor="none")
    ax.hist(data_yes, bins=30, alpha=0.75, color=PALETTE[1], label="Attrition",     edgecolor="none")
    ax.set_title("Monthly Income Distribution by Attrition", fontsize=13, color=ACCENT)
    ax.set_xlabel("Monthly Income", color=TEXT)
    ax.set_ylabel("Count", color=TEXT)
    ax.legend(facecolor=CARD, edgecolor="#333355", labelcolor=TEXT)
    ax.yaxis.grid(True, color="#333355", linestyle="--", alpha=0.5)
    ax.set_axisbelow(True)
    fig.tight_layout()
    return fig


# ── 4. Job Satisfaction vs Attrition ──────────────────────────────────────────
def plot_jobsat_vs_attrition(df: pd.DataFrame) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(8, 4))
    _style_ax(ax, fig)
    grp = df.groupby(["JobSatisfaction", "Attrition"]).size().unstack(fill_value=0)
    grp.plot(kind="bar", ax=ax, color=PALETTE, edgecolor="none", width=0.7)
    ax.set_title("Job Satisfaction vs Attrition", fontsize=13, color=ACCENT)
    ax.set_xlabel("Job Satisfaction Level (1=Low, 4=High)", color=TEXT)
    ax.set_ylabel("Employee Count", color=TEXT)
    ax.tick_params(colors=TEXT, axis="both")
    plt.xticks(rotation=0)
    handles = [mpatches.Patch(color=PALETTE[0], label="No Attrition"),
               mpatches.Patch(color=PALETTE[1], label="Attrition")]
    ax.legend(handles=handles, facecolor=CARD, edgecolor="#333355", labelcolor=TEXT)
    ax.yaxis.grid(True, color="#333355", linestyle="--", alpha=0.5)
    ax.set_axisbelow(True)
    fig.tight_layout()
    return fig


# ── 5. OverTime vs Attrition ──────────────────────────────────────────────────
def plot_overtime_vs_attrition(df: pd.DataFrame) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(7, 4))
    _style_ax(ax, fig)
    grp = df.groupby(["OverTime", "Attrition"]).size().unstack(fill_value=0)
    grp.index = ["No OT" if i == 0 else "OT" for i in grp.index]
    grp.plot(kind="bar", ax=ax, color=PALETTE, edgecolor="none", width=0.5)
    ax.set_title("OverTime vs Attrition", fontsize=13, color=ACCENT)
    ax.set_xlabel("OverTime Status", color=TEXT)
    ax.set_ylabel("Employee Count", color=TEXT)
    ax.tick_params(colors=TEXT)
    plt.xticks(rotation=0)
    handles = [mpatches.Patch(color=PALETTE[0], label="No Attrition"),
               mpatches.Patch(color=PALETTE[1], label="Attrition")]
    ax.legend(handles=handles, facecolor=CARD, edgecolor="#333355", labelcolor=TEXT)
    ax.yaxis.grid(True, color="#333355", linestyle="--", alpha=0.5)
    ax.set_axisbelow(True)
    fig.tight_layout()
    return fig


# ── 6. Top Correlated Features with Attrition ─────────────────────────────────
def plot_top_correlations(df: pd.DataFrame, top_n: int = 12) -> plt.Figure:
    corr_with_target = df.corr()["Attrition"].drop("Attrition").sort_values(key=abs, ascending=False)
    top = corr_with_target.head(top_n)
    colors = [PALETTE[1] if v > 0 else PALETTE[0] for v in top.values]

    fig, ax = plt.subplots(figsize=(9, 5))
    _style_ax(ax, fig)
    ax.barh(top.index[::-1], top.values[::-1], color=colors[::-1], edgecolor="none", height=0.6)
    ax.axvline(0, color=TEXT, linewidth=0.8, alpha=0.5)
    ax.set_title(f"Top {top_n} Features Correlated with Attrition", fontsize=13, color=ACCENT)
    ax.set_xlabel("Pearson Correlation", color=TEXT)
    ax.xaxis.grid(True, color="#333355", linestyle="--", alpha=0.5)
    ax.set_axisbelow(True)
    pos_patch = mpatches.Patch(color=PALETTE[1], label="Positive (↑ Attrition)")
    neg_patch = mpatches.Patch(color=PALETTE[0], label="Negative (↓ Attrition)")
    ax.legend(handles=[pos_patch, neg_patch], facecolor=CARD, edgecolor="#333355", labelcolor=TEXT)
    fig.tight_layout()
    return fig
