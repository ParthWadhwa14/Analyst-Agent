# 📊 Autonomous Data Analyst

A professional, end-to-end data analysis system. Upload a CSV/XLSX and it
produces a **board-ready PDF report with real graphs**, a **cleaned dataset**,
and **ML-ready train/test matrices** — every number computed from your data, not
guessed by an LLM.

## Why this is different from the old version

The previous agents had **no tools**, so they *hallucinated* metrics (the famous
fake "7.8 MSE / 0.88 R²"). This version runs a **deterministic engine** that does
real computation, and uses the LLM only to write the narrative *around real
numbers*.

```
Profile → Clean → EDA (real charts) → Text/Sentiment → Feature Eng →
Train + Tune + Cross-validate models → Forecast → PDF Report
```

## Two modes

The Streamlit app has a mode toggle:

- **🤖 Agentic (CrewAI)** — five specialist LLM agents (strategist → engineer →
  analyst → ML scientist → report writer) drive the work. Crucially, the **ML
  scientist decides which models and hyperparameter grids to train** based on the
  real task type, feature count and class balance — not a hardcoded list. Each
  agent calls tools that perform the real computation. Web search (Serper) is
  attached only to the strategist and used only when domain context is genuinely
  ambiguous — never to fabricate data.
- **⚙️ Deterministic engine** — the fixed, fast pipeline (no agent reasoning).

Both produce the same deliverables. Results persist in `st.session_state`, so
clicking a download button never resets the page.

### Agentic reliability

Small models are unreliable at tool-calling, so the tools are hardened:
- a **fallback LLM** switches Groq models on rate-limit *or* tool-format failure
  (each model has its own TPM bucket) — see `analysts/src/analysts/fallback_llm.py`;
- every tool **resolves the dataset path** against a pinned active run, so a
  hallucinated/mutated path is auto-corrected to one shared workspace;
- tool inputs tolerate hallucinated extra arguments;
- missing upstream state is recomputed on demand.

To enable web search, add `SERPER_API_KEY=...` to `analysts/.env`.

## Architecture

| Layer | What it does |
|---|---|
| `engine/profiling.py` | Classifies every column; computes ranges, missingness, stats |
| `engine/cleaning.py`  | Imputes, dedupes, parses dates, IQR-caps outliers → **cleaned CSV** |
| `engine/eda.py`       | Correlation heatmap, distributions, outliers, category charts (PNG) |
| `engine/text_analysis.py` | VADER sentiment + TF-IDF/K-Means themes on free text |
| `engine/ml.py`        | Auto task detection, leakage-safe pipeline, multi-model GridSearchCV, feature importance, forecast → **ML-ready CSVs** |
| `engine/report.py`    | Number-dense Markdown + embedded charts → **PDF** |
| `engine/llm.py`       | **Groq multi-model fallback ladder** (best model first; on rate limit, resume on the next model) |
| `engine/pipeline.py`  | The planner — orchestrates all stages, writes deliverables |

The Groq fallback ladder (best → fastest):
`gpt-oss-120b → llama-3.3-70b → qwen3-32b → llama-4-scout → gpt-oss-20b → llama-3.1-8b-instant`.

## Setup

```bash
pip install -r requirements.txt
# Put your key in analysts/.env:  GROQ_API_KEY=...
```

## Run it

**Streamlit app (recommended):**
```bash
streamlit run app.py
```
Upload a dataset → get headline metrics, a chart gallery, the full report, and
download buttons for the **PDF**, **cleaned dataset** and **ML-ready matrices**.

**CLI (deterministic engine):**
```bash
cd analysts && pip install -e .
run_crew path/to/data.csv [target_column] ["business context"]
```

**CrewAI multi-agent orchestration** (strategist → engineer → analyst → ML scientist → report writer):
```bash
run_agents path/to/data.csv [target_column] ["business context"]
```
The ML scientist agent autonomously chooses the candidate algorithms and
hyperparameter grids for each dataset.

## Deliverables (per run, in `data/processed/<dataset>/`)

- `<dataset>_report.pdf` — the professional report with embedded graphs
- `<dataset>_report.md` — same report in Markdown
- `<dataset>_cleaned.csv` — cleaned dataset
- `<dataset>_ml_train.csv` / `<dataset>_ml_test.csv` — ML-ready matrices
- `charts/*.png` — every visualization
- `artifacts.json` — all computed metrics (machine-readable)
