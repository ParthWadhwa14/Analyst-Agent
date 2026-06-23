#!/usr/bin/env python
"""
CLI entry points for the Autonomous Data Analyst.

`run` executes the deterministic engine pipeline directly (reliable, always
produces the PDF report + cleaned dataset + ML-ready matrices). `run_agents`
executes the CrewAI multi-agent flow, which orchestrates the same engine.

Usage:
    run_crew <path/to/dataset.csv> [target_variable] [business_context]
"""

import os
import sys
import warnings

from dotenv import load_dotenv

warnings.filterwarnings("ignore", category=SyntaxWarning, module="pysbd")

_HERE = os.path.dirname(__file__)
load_dotenv(os.path.join(_HERE, "..", "..", ".env"))

# Make the repo-root `engine` package importable.
_REPO_ROOT = os.path.abspath(os.path.join(_HERE, "..", "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)


def _args():
    dataset = sys.argv[1] if len(sys.argv) > 1 else "data/raw/sample_sales.csv"
    target = sys.argv[2] if len(sys.argv) > 2 else None
    context = sys.argv[3] if len(sys.argv) > 3 else "Uncover actionable business insights and forecast key metrics."
    return dataset, target, context


def run():
    """Run the deterministic analysis engine on a dataset."""
    from engine import run_pipeline
    dataset, target, context = _args()
    res = run_pipeline(dataset_path=dataset, target=target, business_context=context,
                       api_key=os.getenv("GROQ_API_KEY"))
    print("\n=== DELIVERABLES ===")
    print("PDF report   :", res.get("report_pdf"))
    print("Markdown     :", res.get("report_md"))
    print("Cleaned data :", res.get("cleaned_dataset"))
    print("ML train     :", res.get("ml_train"))
    print("ML test      :", res.get("ml_test"))
    print("Best model   :", res.get("best_model"))
    return res


def run_agents():
    """Run the CrewAI multi-agent orchestration (uses the engine under the hood)."""
    from analysts.crew import DataAnalystCrew
    from engine import workspace as ws
    dataset, target, context = _args()
    ws.set_active(dataset, business_context=context, requested_target=target or "")
    if target:
        ws.update_state(dataset, requested_target=target)
    inputs = {
        "dataset_path": dataset,
        "target_variable": target or "",
        "business_context": context,
    }
    return DataAnalystCrew().crew().kickoff(inputs=inputs)


if __name__ == "__main__":
    run()
