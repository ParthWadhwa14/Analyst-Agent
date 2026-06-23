"""
Deterministic data profiling. Produces the real structural reality of a dataset
(no LLM, no hallucination). Output feeds every downstream stage.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


# Heuristics used to classify each column into an analytical role.
_ID_HINTS = ("id", "uuid", "guid", "index", "code", "sku", "ref")
_DATE_HINTS = ("date", "time", "timestamp", "year", "month", "day", "dt", "period")


def _looks_like_datetime(series: pd.Series) -> bool:
    if pd.api.types.is_datetime64_any_dtype(series):
        return True
    if series.dtype == object:
        sample = series.dropna().astype(str).head(40)
        if len(sample) == 0:
            return False
        ok = 0
        for v in sample:
            try:
                pd.to_datetime(v, errors="raise")
                ok += 1
            except Exception:
                pass
        return ok / max(len(sample), 1) > 0.7
    return False


def classify_column(df: pd.DataFrame, col: str) -> str:
    """Return one of: numeric, categorical, text, datetime, boolean, identifier."""
    s = df[col]
    name = col.lower()
    n = len(s)
    nunique = s.nunique(dropna=True)

    if pd.api.types.is_bool_dtype(s):
        return "boolean"
    if _looks_like_datetime(s) or any(h in name for h in _DATE_HINTS) and s.dtype == object:
        if _looks_like_datetime(s):
            return "datetime"
    if pd.api.types.is_numeric_dtype(s):
        # numeric but clearly an identifier
        if any(h in name for h in _ID_HINTS) and nunique > 0.9 * n:
            return "identifier"
        return "numeric"
    # object / category
    if any(h in name for h in _ID_HINTS) and nunique > 0.9 * n:
        return "identifier"
    # decide text vs categorical by average length and cardinality
    nonnull = s.dropna().astype(str)
    if len(nonnull) == 0:
        return "categorical"
    avg_len = nonnull.str.len().mean()
    avg_words = nonnull.str.split().apply(len).mean()
    # Genuine free text: long entries regardless of how many distinct values exist
    # (review templates repeat, but are still text that deserves sentiment/themes).
    if avg_words >= 5 or avg_len >= 30:
        return "text"
    return "categorical"


def profile_dataset(df: pd.DataFrame) -> dict:
    n_rows, n_cols = df.shape
    roles, definitions, missing, stats = {}, {}, {}, {}

    for col in df.columns:
        role = classify_column(df, col)
        roles[col] = role
        s = df[col]
        miss = int(s.isna().sum())
        missing[col] = {"count": miss, "pct": round(100 * miss / max(n_rows, 1), 2)}

        if role in ("numeric",):
            sv = pd.to_numeric(s, errors="coerce")
            stats[col] = {
                "min": _num(sv.min()), "max": _num(sv.max()),
                "mean": _num(sv.mean()), "median": _num(sv.median()),
                "std": _num(sv.std()), "skew": _num(sv.skew()),
                "unique": int(sv.nunique()),
            }
            definitions[col] = (
                f"Numeric field ranging {stats[col]['min']} to {stats[col]['max']} "
                f"(mean {stats[col]['mean']}, median {stats[col]['median']})."
            )
        elif role in ("categorical", "boolean", "identifier"):
            vc = s.astype(str).value_counts().head(5)
            top = [{"value": k, "count": int(v)} for k, v in vc.items()]
            stats[col] = {"unique": int(s.nunique()), "top_values": top}
            definitions[col] = (
                f"{role.capitalize()} field with {s.nunique()} distinct values; "
                f"most common: {', '.join(t['value'] for t in top[:3])}."
            )
        elif role == "datetime":
            sv = pd.to_datetime(s, errors="coerce")
            stats[col] = {"min": str(sv.min()), "max": str(sv.max()), "unique": int(sv.nunique())}
            definitions[col] = f"Datetime field spanning {sv.min()} to {sv.max()}."
        elif role == "text":
            nonnull = s.dropna().astype(str)
            stats[col] = {
                "unique": int(s.nunique()),
                "avg_chars": _num(nonnull.str.len().mean()),
                "avg_words": _num(nonnull.str.split().apply(len).mean()),
            }
            definitions[col] = (
                f"Free-text field (~{stats[col]['avg_words']} words/entry) "
                f"requiring NLP processing."
            )

    text_cols = [c for c, r in roles.items() if r == "text"]
    numeric_cols = [c for c, r in roles.items() if r == "numeric"]
    categorical_cols = [c for c, r in roles.items() if r in ("categorical", "boolean")]
    datetime_cols = [c for c, r in roles.items() if r == "datetime"]

    dup = int(df.duplicated().sum())
    total_missing = int(df.isna().sum().sum())

    return {
        "metadata": {
            "n_rows": n_rows, "n_cols": n_cols,
            "duplicate_rows": dup,
            "total_missing_cells": total_missing,
            "missing_pct_overall": round(100 * total_missing / max(n_rows * n_cols, 1), 2),
            "memory_kb": round(df.memory_usage(deep=True).sum() / 1024, 1),
        },
        "roles": roles,
        "column_definitions": definitions,
        "missing_values": missing,
        "statistical_summary": stats,
        "text_columns": text_cols,
        "numeric_columns": numeric_cols,
        "categorical_columns": categorical_cols,
        "datetime_columns": datetime_cols,
    }


def _num(x):
    try:
        if x is None or (isinstance(x, float) and (np.isnan(x) or np.isinf(x))):
            return None
        return round(float(x), 4)
    except Exception:
        return None
