"""
Pipeline orchestrator — the planner. Sequences every stage, passes artifacts
forward, writes all deliverables (cleaned dataset, ML-ready matrices, charts,
Markdown + PDF report) and returns a manifest of paths.

This is deterministic and always completes: the LLM is only used to enrich
narrative prose, and every LLM call has a template fallback.
"""

from __future__ import annotations

import os
import json
from datetime import datetime

import pandas as pd

from .llm import GroqLLM
from . import profiling, cleaning, eda as eda_mod, text_analysis, ml as ml_mod, report as report_mod


def _load(path: str) -> pd.DataFrame:
    if path.lower().endswith((".xlsx", ".xls")):
        return pd.read_excel(path)
    return pd.read_csv(path)


def _plan(profile, target, task_guess):
    """Human-readable execution plan (printed to logs)."""
    return [
        f"STAGE 1 · PROFILE   → {profile['metadata']['n_rows']} rows × {profile['metadata']['n_cols']} cols classified",
        f"STAGE 2 · CLEAN     → impute {profile['metadata']['total_missing_cells']} missing cells, "
        f"drop {profile['metadata']['duplicate_rows']} duplicates, cap outliers",
        f"STAGE 3 · EDA       → correlations + distribution/outlier/category charts",
        f"STAGE 4 · TEXT      → {len(profile['text_columns'])} text column(s): sentiment + themes",
        f"STAGE 5 · ML PREP   → encode + scale features (leakage-safe split)",
        f"STAGE 6 · MODEL     → target='{target}' as {task_guess}: train + tune + cross-validate",
        f"STAGE 7 · REPORT    → forecast, narrative (Groq w/ fallback), PDF + datasets",
    ]


def run_pipeline(dataset_path: str, target: str | None = None,
                 business_context: str = "Uncover actionable business insights.",
                 output_dir: str = "data/processed", api_key: str | None = None,
                 progress=print) -> dict:
    os.makedirs(output_dir, exist_ok=True)
    dataset_name = os.path.splitext(os.path.basename(dataset_path))[0]
    run_dir = os.path.join(output_dir, dataset_name)
    charts_dir = os.path.join(run_dir, "charts")
    os.makedirs(charts_dir, exist_ok=True)

    llm = GroqLLM(api_key=api_key)
    progress(f"[planner] LLM ladder ready — leading model: {llm.current_model()}")

    # ---- load ----
    df = _load(dataset_path)
    progress(f"[planner] Loaded '{dataset_name}' — {df.shape[0]} rows × {df.shape[1]} cols")

    # ---- STAGE 1: profile ----
    profile = profiling.profile_dataset(df)
    detected_target = ml_mod.detect_target(df, profile, target)
    task_guess = ml_mod.infer_task_type(df, detected_target) if detected_target else "n/a"
    for line in _plan(profile, detected_target, task_guess):
        progress("  " + line)
    progress("[planner] Executing pipeline...")

    # ---- STAGE 2: clean ----
    clean_df, actions, clean_summary = cleaning.clean_dataset(df, profile)
    cleaned_path = os.path.join(run_dir, f"{dataset_name}_cleaned.csv")
    clean_df.to_csv(cleaned_path, index=False)
    progress(f"[2/7] Cleaned dataset saved → {cleaned_path}")

    # ---- STAGE 3: EDA ----
    eda_out = eda_mod.run_eda(clean_df, profile, charts_dir, target=detected_target)
    progress(f"[3/7] EDA complete — {len(eda_out['charts'])} charts, "
             f"{len(eda_out['correlation_findings'])} correlation pairs")

    # ---- STAGE 4: text ----
    text_out = text_analysis.analyze_text(clean_df, profile["text_columns"], llm=llm)
    progress(f"[4/7] Text analysis — {len(text_out.get('columns', {}))} text column(s) processed")

    # ---- STAGE 5+6: ML prep + train ----
    ml_out = {}
    if detected_target:
        ml_out = ml_mod.run_ml(clean_df, profile, detected_target, charts_dir, run_dir, dataset_name)
        if "error" in ml_out:
            progress(f"[5-6/7] Modeling skipped: {ml_out['error']}")
        else:
            progress(f"[5-6/7] Trained {len(ml_out['results'])} models — best: {ml_out['best_model']}")
    else:
        progress("[5-6/7] No target variable detected — modeling skipped")

    # ---- assemble artifacts ----
    artifacts = {
        "dataset_name": dataset_name,
        "context": {"target": detected_target, "business_context": business_context},
        "profile": profile,
        "cleaning": {"actions": actions, "summary": clean_summary},
        "clean_rows": int(len(clean_df)),
        "eda": eda_out,
        "text": text_out,
        "ml": ml_out if ml_out and "error" not in ml_out else {},
    }

    # persist machine-readable artifacts
    with open(os.path.join(run_dir, "artifacts.json"), "w") as f:
        json.dump(_jsonable(artifacts), f, indent=2, default=str)

    # ---- STAGE 7: report ----
    progress("[7/7] Writing report narrative (Groq with fallback)...")
    markdown = report_mod.build_report(artifacts, llm=llm)
    md_path = os.path.join(run_dir, f"{dataset_name}_report.md")
    with open(md_path, "w") as f:
        f.write(markdown)
    pdf_path = report_mod.render_pdf(markdown, os.path.join(run_dir, f"{dataset_name}_report.pdf"))
    progress(f"[7/7] Report ready — PDF: {pdf_path}")

    return {
        "dataset_name": dataset_name,
        "run_dir": run_dir,
        "cleaned_dataset": cleaned_path,
        "ml_train": ml_out.get("ml_train_path") if ml_out else None,
        "ml_test": ml_out.get("ml_test_path") if ml_out else None,
        "report_md": md_path,
        "report_pdf": pdf_path,
        "markdown": markdown,
        "charts": [c["path"] for c in eda_out.get("charts", [])] +
                  ([c["path"] for c in ml_out.get("charts", [])] if ml_out else []),
        "artifacts": artifacts,
        "target": detected_target,
        "best_model": ml_out.get("best_model") if ml_out else None,
    }


def _jsonable(obj):
    """Strip non-serialisable objects (e.g. correlation matrix DataFrames already dict)."""
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_jsonable(v) for v in obj]
    return obj
