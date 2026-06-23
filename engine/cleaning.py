"""
Deterministic cleaning: missing-value imputation, duplicate removal, datetime
coercion, and IQR outlier capping. Returns the cleaned frame plus a human
readable log of every action (so the report can cite exactly what was done).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def clean_dataset(df: pd.DataFrame, profile: dict):
    actions = []
    out = df.copy()
    summary = {"imputed": {}, "outliers_capped": {}, "dropped_columns": [],
               "duplicates_removed": 0, "datetime_converted": []}

    # 1. Drop fully-empty columns
    empty_cols = [c for c in out.columns if out[c].isna().all()]
    if empty_cols:
        out = out.drop(columns=empty_cols)
        summary["dropped_columns"] = empty_cols
        actions.append(f"Dropped {len(empty_cols)} fully-empty column(s): {empty_cols}.")

    # 2. Remove duplicate rows
    dup = int(out.duplicated().sum())
    if dup:
        out = out.drop_duplicates().reset_index(drop=True)
        summary["duplicates_removed"] = dup
        actions.append(f"Removed {dup} exact duplicate row(s).")

    roles = profile.get("roles", {})

    # 3. Datetime coercion
    for col in profile.get("datetime_columns", []):
        if col in out.columns:
            out[col] = pd.to_datetime(out[col], errors="coerce")
            summary["datetime_converted"].append(col)
    if summary["datetime_converted"]:
        actions.append(f"Converted to datetime: {summary['datetime_converted']}.")

    # 4. Impute missing values
    for col in out.columns:
        miss = int(out[col].isna().sum())
        if miss == 0:
            continue
        role = roles.get(col, "")
        if role == "numeric" or pd.api.types.is_numeric_dtype(out[col]):
            fill = float(out[col].median())
            out[col] = out[col].fillna(fill)
            summary["imputed"][col] = {"strategy": "median", "value": round(fill, 4), "count": miss}
            actions.append(f"Imputed {miss} missing value(s) in '{col}' with median ({round(fill,4)}).")
        else:
            mode = out[col].mode(dropna=True)
            fill = mode.iloc[0] if len(mode) else "Unknown"
            out[col] = out[col].fillna(fill)
            summary["imputed"][col] = {"strategy": "mode", "value": str(fill), "count": miss}
            actions.append(f"Imputed {miss} missing value(s) in '{col}' with mode ('{fill}').")

    # 5. Outlier capping (IQR) on numeric columns only
    for col in profile.get("numeric_columns", []):
        if col not in out.columns:
            continue
        s = pd.to_numeric(out[col], errors="coerce")
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr = q3 - q1
        if iqr <= 0 or np.isnan(iqr):
            continue
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        n_out = int(((s < lo) | (s > hi)).sum())
        if n_out > 0:
            out[col] = s.clip(lower=lo, upper=hi)
            summary["outliers_capped"][col] = {"count": n_out, "lower": round(float(lo), 4),
                                               "upper": round(float(hi), 4)}
            actions.append(f"Capped {n_out} outlier(s) in '{col}' to [{round(float(lo),2)}, {round(float(hi),2)}] (IQR rule).")

    if not actions:
        actions.append("No cleaning actions required — dataset was already complete and consistent.")

    return out, actions, summary
