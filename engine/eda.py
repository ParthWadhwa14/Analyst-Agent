"""
Exploratory Data Analysis: real correlations, distributions, outlier views and
category breakdowns -> rendered to PNG charts that get embedded in the PDF.
"""

from __future__ import annotations

import os
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")  # headless / thread-safe
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid", palette="deep")
plt.rcParams.update({"figure.dpi": 130, "savefig.bbox": "tight", "font.size": 10})

ACCENT = "#2563eb"


def _save(fig, charts_dir, name):
    path = os.path.join(charts_dir, name)
    fig.savefig(path)
    plt.close(fig)
    return path


def run_eda(df: pd.DataFrame, profile: dict, charts_dir: str, target: str | None = None) -> dict:
    os.makedirs(charts_dir, exist_ok=True)
    numeric_cols = [c for c in profile.get("numeric_columns", []) if c in df.columns]
    cat_cols = [c for c in profile.get("categorical_columns", []) if c in df.columns]
    dt_cols = [c for c in profile.get("datetime_columns", []) if c in df.columns]
    charts = []
    corr_findings = []

    # --- Correlation heatmap ---
    corr_matrix = None
    if len(numeric_cols) >= 2:
        corr_matrix = df[numeric_cols].corr(numeric_only=True)
        fig, ax = plt.subplots(figsize=(min(1.1 * len(numeric_cols) + 2, 12),
                                         min(0.9 * len(numeric_cols) + 2, 10)))
        sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="coolwarm", center=0,
                    linewidths=0.5, ax=ax, cbar_kws={"shrink": 0.8})
        ax.set_title("Correlation Matrix (numeric features)", fontweight="bold")
        charts.append({"path": _save(fig, charts_dir, "correlation_heatmap.png"),
                       "title": "Correlation Matrix",
                       "caption": "Pearson correlation across all numeric features."})

        # extract strongest pairs
        pairs = []
        cols = corr_matrix.columns
        for i in range(len(cols)):
            for j in range(i + 1, len(cols)):
                pairs.append((cols[i], cols[j], float(corr_matrix.iloc[i, j])))
        pairs = [p for p in pairs if not np.isnan(p[2])]
        pairs.sort(key=lambda x: abs(x[2]), reverse=True)
        corr_findings = [{"a": a, "b": b, "r": round(r, 3)} for a, b, r in pairs[:8]]

    # --- Distributions of numeric features ---
    if numeric_cols:
        cols = numeric_cols[:9]
        ncol = min(3, len(cols))
        nrow = int(np.ceil(len(cols) / ncol))
        fig, axes = plt.subplots(nrow, ncol, figsize=(5 * ncol, 3.3 * nrow))
        axes = np.array(axes).reshape(-1)
        for k, c in enumerate(cols):
            sns.histplot(df[c].dropna(), kde=True, ax=axes[k], color=ACCENT)
            axes[k].set_title(c, fontsize=10)
            axes[k].set_xlabel("")
        for k in range(len(cols), len(axes)):
            axes[k].axis("off")
        fig.suptitle("Distributions of Numeric Features", fontweight="bold")
        fig.tight_layout()
        charts.append({"path": _save(fig, charts_dir, "distributions.png"),
                       "title": "Numeric Distributions",
                       "caption": "Histograms with kernel-density overlays for numeric fields."})

    # --- Outlier boxplots (on standardized scale) ---
    if len(numeric_cols) >= 1:
        cols = numeric_cols[:8]
        std = df[cols].apply(lambda s: (s - s.mean()) / (s.std() + 1e-9))
        fig, ax = plt.subplots(figsize=(min(1.3 * len(cols) + 2, 12), 4.5))
        sns.boxplot(data=std, ax=ax, color="#93c5fd")
        ax.set_title("Outlier Profile (standardized)", fontweight="bold")
        ax.set_ylabel("z-score")
        plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
        charts.append({"path": _save(fig, charts_dir, "outliers_box.png"),
                       "title": "Outlier Profile",
                       "caption": "Standardized box plots; points beyond whiskers are outliers."})

    # --- Top categorical breakdowns ---
    for c in cat_cols[:2]:
        vc = df[c].astype(str).value_counts().head(10)
        if vc.empty:
            continue
        fig, ax = plt.subplots(figsize=(7, 4))
        sns.barplot(x=vc.values, y=vc.index, ax=ax, color=ACCENT)
        ax.set_title(f"Top categories — {c}", fontweight="bold")
        ax.set_xlabel("count")
        charts.append({"path": _save(fig, charts_dir, f"cat_{_slug(c)}.png"),
                       "title": f"Category breakdown: {c}",
                       "caption": f"Frequency of the most common values in '{c}'."})

    # --- Target relationship / time series ---
    if target and target in df.columns:
        if dt_cols and pd.api.types.is_numeric_dtype(df[target]):
            dcol = dt_cols[0]
            ts = df[[dcol, target]].dropna().sort_values(dcol)
            ts = ts.groupby(pd.Grouper(key=dcol, freq="ME"))[target].mean().dropna()
            if len(ts) >= 3:
                fig, ax = plt.subplots(figsize=(9, 4))
                ax.plot(ts.index, ts.values, marker="o", color=ACCENT)
                ax.set_title(f"{target} over time (monthly mean)", fontweight="bold")
                charts.append({"path": _save(fig, charts_dir, "target_timeseries.png"),
                               "title": f"{target} Trend",
                               "caption": f"Monthly average of {target} across the observed period."})
        if pd.api.types.is_numeric_dtype(df[target]):
            fig, ax = plt.subplots(figsize=(7, 4))
            sns.histplot(df[target].dropna(), kde=True, ax=ax, color="#16a34a")
            ax.set_title(f"Target distribution — {target}", fontweight="bold")
            charts.append({"path": _save(fig, charts_dir, "target_dist.png"),
                           "title": f"Target distribution: {target}",
                           "caption": f"Distribution of the prediction target '{target}'."})

    return {
        "charts": charts,
        "correlation_findings": corr_findings,
        "correlation_matrix": corr_matrix.round(3).to_dict() if corr_matrix is not None else {},
        "numeric_summary": df[numeric_cols].describe().round(3).to_dict() if numeric_cols else {},
    }


def _slug(s: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in str(s))[:30]
