"""
Autonomous Data Analyst — Streamlit front end.

Two modes:
  • 🤖 Agentic (CrewAI)  — LLM agents decide the target, the models and the
    hyperparameter grids, and orchestrate tools that do the real computation.
  • ⚙️ Deterministic engine — the fixed, fast pipeline (no agent reasoning).

Both produce: a professional PDF report (with real graphs), the cleaned dataset,
and the ML-ready train/test matrices. Results persist in session state so
clicking a download button never resets the page.
"""

import os
import sys
import queue
import threading

import streamlit as st
import pandas as pd
from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(__file__), "analysts", ".env"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "analysts", "src"))

from engine import run_pipeline
from engine import workspace as ws

st.set_page_config(page_title="Autonomous Data Analyst AI", page_icon="📊", layout="wide")


# ----------------------------- runners -------------------------------------- #
def deterministic_run(kwargs):
    return run_pipeline(**kwargs)


def agentic_run(kwargs):
    """Run the CrewAI multi-agent flow, then collect deliverables from the workspace."""
    from analysts.crew import DataAnalystCrew
    dataset_path = kwargs["dataset_path"]
    ws.set_active(dataset_path, business_context=kwargs.get("business_context", ""),
                  requested_target=kwargs.get("target") or "")
    if kwargs.get("target"):
        ws.update_state(dataset_path, requested_target=kwargs["target"])
    inputs = {
        "dataset_path": dataset_path,
        "target_variable": kwargs.get("target") or "",
        "business_context": kwargs.get("business_context", ""),
    }
    crew_output = DataAnalystCrew().crew().kickoff(inputs=inputs)

    state = ws.load_state(dataset_path)
    run_dir = ws.run_dir(dataset_path)
    name = state.get("dataset_name", ws.dataset_name(dataset_path))
    md_path = os.path.join(run_dir, f"{name}_report.md")
    pdf_path = os.path.join(run_dir, f"{name}_report.pdf")
    markdown = open(md_path).read() if os.path.exists(md_path) else \
        "### Agent briefing\n\n" + str(crew_output)
    ml = state.get("ml", {})
    charts_dir = os.path.join(run_dir, "charts")
    charts = ([os.path.join(charts_dir, f) for f in sorted(os.listdir(charts_dir))
               if f.endswith(".png")] if os.path.isdir(charts_dir) else [])
    return {
        "dataset_name": name,
        "report_pdf": pdf_path if os.path.exists(pdf_path) else None,
        "report_md": md_path,
        "cleaned_dataset": state.get("cleaned_path"),
        "ml_train": ml.get("ml_train_path"),
        "ml_test": ml.get("ml_test_path"),
        "markdown": markdown,
        "charts": charts,
        "artifacts": {"profile": state.get("profile", {"metadata": {}}), "ml": ml},
        "best_model": ml.get("best_model"),
        "target": state.get("ml_target") or state.get("suggested_target"),
        "agent_briefing": str(crew_output),
    }


# --------------------------- log streaming ---------------------------------- #
class StreamlitLogBuffer:
    def __init__(self, q):
        self.queue = q
        self.terminal = sys.stdout

    def write(self, buf):
        self.terminal.write(buf)
        self.queue.put(buf)

    def flush(self):
        self.terminal.flush()


def run_in_thread(runner, kwargs, log_queue, result_container):
    old = sys.stdout
    sys.stdout = StreamlitLogBuffer(log_queue)
    try:
        result_container["result"] = runner(kwargs)
    except Exception as e:
        import traceback
        result_container["error"] = f"{e}\n{traceback.format_exc()}"
    finally:
        sys.stdout = old
        log_queue.put("CRITICAL_EOF")


# ------------------------------- UI ----------------------------------------- #
st.title("📊 Autonomous Data Analyst")
st.caption("Upload a dataset → professional PDF report, cleaned data, ML models and a forecast.")
st.markdown("---")

c1, c2 = st.columns([2, 1])
with c1:
    uploaded_file = st.file_uploader("Upload dataset", type=["csv", "xlsx"])
    target_input = st.text_input("Target variable (optional)", placeholder="blank = auto-detect")
    context_input = st.text_area("Business context (optional)", height=80,
                                 placeholder="e.g. Forecast quarterly sales and find revenue drivers")
with c2:
    mode = st.radio("Analysis mode",
                    ["🤖 Agentic (CrewAI)", "⚙️ Deterministic engine"],
                    help="Agentic: LLM agents decide the target, models and hyperparameters. "
                         "Deterministic: fixed fast pipeline.")
    st.caption("Agentic mode showcases multi-agent reasoning; it is slower and uses more tokens.")

execute = st.button("🚀 Run Analysis", use_container_width=True, type="primary")
st.markdown("---")

if execute:
    if not uploaded_file:
        st.error("Please upload a dataset first.")
        st.stop()

    os.makedirs("data/raw", exist_ok=True)
    file_path = os.path.join("data/raw", uploaded_file.name)
    with open(file_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    st.success(f"Ingested `{uploaded_file.name}`")

    kwargs = {
        "dataset_path": file_path,
        "target": target_input.strip() or None,
        "business_context": context_input.strip() or "Uncover actionable business insights and forecast key metrics.",
    }
    if mode.startswith("⚙️"):
        kwargs["api_key"] = os.getenv("GROQ_API_KEY")
        runner = deterministic_run
    else:
        runner = agentic_run

    log_queue = queue.Queue()
    result_container = {"result": None, "error": None}
    thread = threading.Thread(target=run_in_thread, args=(runner, kwargs, log_queue, result_container))
    thread.start()

    with st.expander("🕵️ Live execution log", expanded=True):
        ph = st.empty()
        full = f"Running {mode}...\n"
        ph.code(full, language="text")
        while thread.is_alive() or not log_queue.empty():
            try:
                chunk = log_queue.get(timeout=0.1)
                if chunk == "CRITICAL_EOF":
                    break
                full += chunk
                ph.code(full[-9000:], language="text")
            except queue.Empty:
                continue
    thread.join()

    if result_container["error"]:
        st.session_state["error"] = result_container["error"]
        st.session_state.pop("res", None)
    else:
        st.session_state["res"] = result_container["result"]
        st.session_state["mode"] = mode
        st.session_state.pop("error", None)


# --------- render persisted results (survives download-button reruns) -------- #
if st.session_state.get("error"):
    st.error("Run failed:")
    st.code(st.session_state["error"])

res = st.session_state.get("res")
if res:
    st.success(f"✅ Analysis complete via {st.session_state.get('mode','')} — deliverables below.")

    ml = res["artifacts"].get("ml", {})
    meta = res["artifacts"].get("profile", {}).get("metadata", {})
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Records", f"{meta.get('n_rows','—'):,}" if isinstance(meta.get('n_rows'), int) else "—")
    m2.metric("Fields", meta.get("n_cols", "—"))
    if ml.get("best_metrics"):
        bm = ml["best_metrics"]
        m3.metric("Best model", ml.get("best_model", "—"))
        m4.metric("R² (test)" if ml.get("task_type") == "regression" else "F1 (test)",
                  bm.get("r2") if ml.get("task_type") == "regression" else bm.get("f1"))
    if ml.get("model_selection"):
        st.caption(f"🧠 Model selection: **{ml['model_selection']}**")

    st.subheader("📥 Deliverables")
    d1, d2, d3, d4 = st.columns(4)
    def _dl(col, path, label, fname, mime):
        if path and os.path.exists(path):
            with open(path, "rb") as f:
                col.download_button(label, f.read(), file_name=fname, mime=mime, use_container_width=True)
    _dl(d1, res.get("report_pdf"), "📄 PDF Report", f"{res['dataset_name']}_report.pdf", "application/pdf")
    _dl(d2, res.get("cleaned_dataset"), "🧹 Cleaned Data", f"{res['dataset_name']}_cleaned.csv", "text/csv")
    _dl(d3, res.get("ml_train"), "🤖 ML train", f"{res['dataset_name']}_ml_train.csv", "text/csv")
    _dl(d4, res.get("ml_test"), "🤖 ML test", f"{res['dataset_name']}_ml_test.csv", "text/csv")

    if res.get("agent_briefing"):
        with st.expander("🧠 Agent executive briefing"):
            st.markdown(res["agent_briefing"])

    if res.get("charts"):
        st.subheader("📈 Visualizations")
        cols = st.columns(2)
        for i, cpath in enumerate([c for c in res["charts"] if os.path.exists(c)]):
            cols[i % 2].image(cpath, use_container_width=True)

    st.subheader("📝 Full Report")
    st.markdown(res["markdown"])
