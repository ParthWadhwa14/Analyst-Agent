"""
Granular CrewAI tools backed by the real analysis engine.

The agents orchestrate (decide WHAT to do and WHICH models/hyperparameters to
try); these tools execute real computation and persist artifacts to a shared
workspace. No tool ever invents a number.

Robustness (small models are unreliable at tool calls):
  * every tool resolves the dataset_path against the pinned active run, so a
    hallucinated/mutated path is auto-corrected;
  * inputs allow extra properties and every _run swallows unknown kwargs, so a
    hallucinated argument name never hard-fails the run;
  * missing upstream state (e.g. profile) is recomputed on demand.
"""

from __future__ import annotations

import os
import sys
import json
from typing import Type
from pydantic import BaseModel, Field, ConfigDict
from crewai.tools import BaseTool

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from engine import workspace as ws
from engine import profiling, cleaning, eda as eda_mod, text_analysis, ml as ml_mod, report as report_mod
from engine.llm import GroqLLM
from engine._warnsafe import tolerant_warnings


def _llm():
    return GroqLLM(api_key=os.getenv("GROQ_API_KEY"))


def _ensure_profile(dataset_path: str) -> dict:
    """Return state with a guaranteed profile (recompute if an upstream step was skipped)."""
    state = ws.load_state(dataset_path)
    if "profile" not in state:
        df = ws.load_raw(dataset_path)
        profile = profiling.profile_dataset(df)
        req = ws.get_active().get("requested_target")
        state = ws.update_state(dataset_path, profile=profile,
                                suggested_target=ml_mod.detect_target(df, profile, req),
                                suggested_task="")
    return state


class _Base(BaseModel):
    model_config = ConfigDict(extra="allow")  # tolerate hallucinated extra keys


# --------------------------------------------------------------------------- #
class PathInput(_Base):
    dataset_path: str = Field(..., description="The ORIGINAL raw dataset path used across the whole run.")


class ProfileDatasetTool(BaseTool):
    name: str = "profile_dataset"
    description: str = (
        "Profile a dataset: real row/column counts, per-column role (numeric/categorical/text/"
        "datetime/identifier), missing-value percentages, statistical ranges, a suggested target "
        "variable and whether it's regression or classification. ALWAYS call this first. "
        "Pass dataset_path = the original dataset file path. Returns compact JSON."
    )
    args_schema: Type[BaseModel] = PathInput

    def _run(self, dataset_path: str = "", **_) -> str:
        dataset_path = ws.resolve(dataset_path)
        df = ws.load_raw(dataset_path)
        profile = profiling.profile_dataset(df)
        requested = ws.load_state(dataset_path).get("requested_target") or ws.get_active().get("requested_target")
        suggested = ml_mod.detect_target(df, profile, requested)
        task = ml_mod.infer_task_type(df, suggested) if suggested else "n/a"
        ws.update_state(dataset_path, profile=profile, suggested_target=suggested, suggested_task=task)
        return json.dumps({
            "metadata": profile["metadata"], "roles": profile["roles"],
            "missing_values_pct": {k: v["pct"] for k, v in profile["missing_values"].items()},
            "numeric_columns": profile["numeric_columns"],
            "categorical_columns": profile["categorical_columns"],
            "text_columns": profile["text_columns"], "datetime_columns": profile["datetime_columns"],
            "suggested_target": suggested, "suggested_task_type": task,
        }, default=str)


class CleanDatasetTool(BaseTool):
    name: str = "clean_dataset"
    description: str = (
        "Clean the profiled dataset: impute missing values, drop duplicates, parse dates and cap "
        "outliers (IQR). Saves a cleaned CSV internally. Call after profile_dataset. Returns the "
        "actions taken and the cleaned row count. KEEP using the original dataset_path afterwards."
    )
    args_schema: Type[BaseModel] = PathInput

    def _run(self, dataset_path: str = "", **_) -> str:
        dataset_path = ws.resolve(dataset_path)
        state = _ensure_profile(dataset_path)
        profile = state["profile"]
        df = ws.load_raw(dataset_path)
        clean_df, actions, summary = cleaning.clean_dataset(df, profile)
        cleaned_path = os.path.join(ws.run_dir(dataset_path), f"{ws.dataset_name(dataset_path)}_cleaned.csv")
        clean_df.to_csv(cleaned_path, index=False)
        ws.update_state(dataset_path, cleaned_path=cleaned_path, clean_rows=int(len(clean_df)),
                        cleaning={"actions": actions, "summary": summary})
        return json.dumps({"actions": actions, "rows_after": int(len(clean_df)),
                           "note": "Cleaning stored internally. Keep passing the original dataset_path."},
                          default=str)


class ExploreInput(_Base):
    dataset_path: str = Field(..., description="The ORIGINAL raw dataset path used across the whole run.")
    target: str = Field("", description="Target column (optional; improves target-focused charts).")


class ExploreDataTool(BaseTool):
    name: str = "explore_data"
    description: str = (
        "Run EDA on the cleaned data: correlation matrix, distributions, outliers and category "
        "breakdowns, rendered to real chart PNGs. Returns the strongest correlation pairs."
    )
    args_schema: Type[BaseModel] = ExploreInput

    def _run(self, dataset_path: str = "", target: str = "", **_) -> str:
        dataset_path = ws.resolve(dataset_path)
        state = _ensure_profile(dataset_path)
        profile = state["profile"]
        df = ws.load_working(dataset_path)
        tgt = target or state.get("requested_target") or state.get("suggested_target")
        with tolerant_warnings():
            out = eda_mod.run_eda(df, profile, ws.charts_dir(dataset_path), target=tgt)
        ws.update_state(dataset_path, eda=out)
        return json.dumps({"correlation_findings": out["correlation_findings"],
                           "charts_generated": len(out["charts"])}, default=str)


class AnalyzeTextTool(BaseTool):
    name: str = "analyze_text"
    description: str = (
        "Analyze free-text columns: VADER sentiment and TF-IDF/K-Means themes. Only useful if the "
        "profile reported text_columns. Returns sentiment + themes per column."
    )
    args_schema: Type[BaseModel] = PathInput

    def _run(self, dataset_path: str = "", **_) -> str:
        dataset_path = ws.resolve(dataset_path)
        state = _ensure_profile(dataset_path)
        text_cols = state["profile"].get("text_columns", [])
        if not text_cols:
            ws.update_state(dataset_path, text={"columns": {}, "summary": "No text columns."})
            return json.dumps({"message": "No free-text columns to analyze."})
        df = ws.load_working(dataset_path)
        with tolerant_warnings():
            out = text_analysis.analyze_text(df, text_cols, llm=_llm())
        ws.update_state(dataset_path, text=out)
        return json.dumps({"summary": out["summary"], "columns": list(out["columns"].keys())}, default=str)


class PrepareMLInput(_Base):
    dataset_path: str = Field(..., description="The ORIGINAL raw dataset path used across the whole run.")
    target: str = Field("", description="Target column to predict. Empty = use the suggested/requested target.")


class PrepareMLDataTool(BaseTool):
    name: str = "prepare_ml_data"
    description: str = (
        "Prepare leakage-safe ML matrices for the target: imputation, scaling, one-hot encoding, "
        "stratified train/test split. Exports ML-ready CSVs. Returns the TASK TYPE, feature count, "
        "feature names, class balance and the AVAILABLE model names — the information you need to "
        "CHOOSE which models and hyperparameters to train next."
    )
    args_schema: Type[BaseModel] = PrepareMLInput

    def _run(self, dataset_path: str = "", target: str = "", **_) -> str:
        dataset_path = ws.resolve(dataset_path)
        state = _ensure_profile(dataset_path)
        profile = state["profile"]
        df = ws.load_working(dataset_path)
        tgt = ml_mod.detect_target(df, profile,
                                   target or state.get("requested_target") or state.get("suggested_target"))
        if not tgt:
            return json.dumps({"error": "No suitable target variable found."})
        design = ml_mod.build_design(df, profile, tgt, ws.run_dir(dataset_path), ws.dataset_name(dataset_path))
        meta = {"target": tgt, "task": design["task"], "n_features": len(design["feat_names"]),
                "feature_names": design["feat_names"][:40], "class_balance": design["class_balance"],
                "train_rows": int(len(design["X_train"])), "test_rows": int(len(design["X_test"])),
                "available_models": list((ml_mod.REG_MODELS if design["task"] == "regression"
                                          else ml_mod.CLF_MODELS).keys())}
        ws.update_state(dataset_path, ml_target=tgt, ml_meta=meta)
        return json.dumps(meta, default=str)


class TrainModelsInput(_Base):
    dataset_path: str = Field(..., description="The ORIGINAL raw dataset path used across the whole run.")
    target: str = Field("", description="Target column. Empty = the prepared target.")
    model_specs: str = Field(
        "[]",
        description=(
            "JSON list of models AND hyperparameter grids YOU choose for the task type from "
            "prepare_ml_data. Example: "
            '[{"name":"RandomForest","params":{"n_estimators":[200,400],"max_depth":[5,10,null]}},'
            '{"name":"GradientBoosting","params":{"n_estimators":[150],"learning_rate":[0.05,0.1]}}]. '
            "List values become a GridSearchCV grid; scalars are fixed. Use ONLY model names from "
            "prepare_ml_data's available_models. If omitted, a sensible default set is used."),
    )


class TrainModelsTool(BaseTool):
    name: str = "train_models"
    description: str = (
        "Train and cross-validate EXACTLY the models and hyperparameter grids you specify, on the "
        "prepared data. Computes real held-out metrics (R2/MAE/RMSE or Accuracy/F1/precision/recall), "
        "feature importance and a forecast. Returns the full comparison so you can judge results and "
        "refine your model set if needed."
    )
    args_schema: Type[BaseModel] = TrainModelsInput

    def _run(self, dataset_path: str = "", target: str = "", model_specs: str = "[]", **_) -> str:
        dataset_path = ws.resolve(dataset_path)
        state = _ensure_profile(dataset_path)
        profile = state["profile"]
        df = ws.load_working(dataset_path)
        tgt = ml_mod.detect_target(df, profile,
                                   target or state.get("ml_target") or state.get("requested_target")
                                   or state.get("suggested_target"))
        try:
            specs = json.loads(model_specs) if isinstance(model_specs, str) else (model_specs or [])
        except Exception:
            specs = []
        with tolerant_warnings():
            out = ml_mod.run_ml_with_specs(df, profile, tgt, specs, ws.charts_dir(dataset_path),
                                           ws.run_dir(dataset_path), ws.dataset_name(dataset_path))
        ws.update_state(dataset_path, ml=out)
        return json.dumps({
            "task_type": out.get("task_type"), "target": out.get("target"),
            "model_selection": out.get("model_selection"), "results": out.get("results"),
            "best_model": out.get("best_model"), "best_metrics": out.get("best_metrics"),
            "feature_importance": out.get("feature_importance", [])[:8], "forecast": out.get("forecast"),
        }, default=str)


class CompileReportTool(BaseTool):
    name: str = "compile_report"
    description: str = (
        "Assemble the final professional PDF + Markdown report from ALL persisted artifacts (profile, "
        "cleaning, EDA, text, model results, forecast) with embedded charts and real numbers. Call "
        "this LAST. Only needs dataset_path. Returns the deliverable file paths."
    )
    args_schema: Type[BaseModel] = PathInput

    def _run(self, dataset_path: str = "", **_) -> str:
        dataset_path = ws.resolve(dataset_path)
        state = _ensure_profile(dataset_path)
        business_context = ws.get_active().get("business_context") or "Uncover actionable business insights."
        artifacts = {
            "dataset_name": state["dataset_name"],
            "context": {"target": state.get("ml_target") or state.get("suggested_target"),
                        "business_context": business_context, "external_context": ""},
            "profile": state["profile"],
            "cleaning": state.get("cleaning", {"actions": [], "summary": {}}),
            "clean_rows": state.get("clean_rows", state["profile"]["metadata"]["n_rows"]),
            "eda": state.get("eda", {"charts": [], "correlation_findings": []}),
            "text": state.get("text", {"columns": {}}),
            "ml": state.get("ml", {}),
        }
        with tolerant_warnings():
            markdown = report_mod.build_report(artifacts, llm=_llm())
        run_dir = ws.run_dir(dataset_path)
        name = state["dataset_name"]
        md_path = os.path.join(run_dir, f"{name}_report.md")
        with open(md_path, "w") as f:
            f.write(markdown)
        pdf_path = report_mod.render_pdf(markdown, os.path.join(run_dir, f"{name}_report.pdf"))
        ml = state.get("ml", {})
        return json.dumps({"report_pdf": pdf_path, "report_md": md_path,
                           "cleaned_dataset": state.get("cleaned_path"),
                           "ml_train": ml.get("ml_train_path"), "ml_test": ml.get("ml_test_path"),
                           "best_model": ml.get("best_model"), "best_metrics": ml.get("best_metrics")},
                          default=str)


def get_web_search_tool():
    """Serper web search — only instantiated if SERPER_API_KEY is set."""
    if not os.getenv("SERPER_API_KEY"):
        return None
    try:
        from crewai_tools import SerperDevTool
        return SerperDevTool()
    except Exception:
        return None


# Aggregate one-call pipeline (kept for convenience / non-agentic callers).
class AnalysisInput(_Base):
    dataset_path: str = Field(..., description="Path to the CSV/XLSX dataset.")
    target_variable: str = Field("", description="Target column. Empty = auto-detect.")
    business_context: str = Field("Uncover actionable business insights.", description="Business framing.")


class RunAnalysisPipelineTool(BaseTool):
    name: str = "run_analysis_pipeline"
    description: str = ("Run the full deterministic pipeline end-to-end in one call. Returns deliverable paths.")
    args_schema: Type[BaseModel] = AnalysisInput

    def _run(self, dataset_path: str = "", target_variable: str = "",
             business_context: str = "Uncover actionable business insights.", **_) -> str:
        from engine import run_pipeline
        dataset_path = ws.resolve(dataset_path)
        res = run_pipeline(dataset_path, target=target_variable or None,
                           business_context=business_context, api_key=os.getenv("GROQ_API_KEY"))
        ml = res["artifacts"].get("ml", {})
        return json.dumps({"best_model": res.get("best_model"), "best_metrics": ml.get("best_metrics", {}),
                           "report_pdf": res.get("report_pdf"), "cleaned_dataset": res.get("cleaned_dataset"),
                           "ml_train": res.get("ml_train"), "ml_test": res.get("ml_test")}, default=str)


MyCustomTool = RunAnalysisPipelineTool
