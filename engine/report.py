"""
Report assembly. Turns the real artifacts (profile, cleaning log, EDA stats,
text themes, ML metrics, forecast) into a long, professional, number-dense
Markdown report with embedded charts, then renders it to PDF.

Narrative prose is written by the LLM (Groq, with fallback) but is ALWAYS
grounded in the real numbers passed to it. If no LLM is available, a
deterministic template provides equally number-dense prose so the report never
degrades into vague filler.
"""

from __future__ import annotations

import os
from datetime import datetime


def _llm_section(llm, title, facts, audience_hint, min_words, fallback):
    """Ask the LLM to write one section from hard facts; fall back to template."""
    if llm is not None and llm.available:
        prompt = (
            f"Write the '{title}' section of a professional data-analysis report for "
            f"{audience_hint}.\n\nUSE ONLY THESE FACTS (cite the exact numbers, never invent any):\n"
            f"{facts}\n\nRULES:\n"
            f"- At least {min_words} words.\n"
            f"- Cite specific numbers/percentages/metrics from the facts above.\n"
            f"- No code. No bullet-only output — write in full, flowing paragraphs (bullets allowed for lists).\n"
            f"- Confident consulting tone; explain what each number MEANS for the business.\n"
            f"- Do NOT repeat the section heading; start directly with the prose."
        )
        out = llm.complete(prompt, system="You are a senior analytics consultant writing a board-level report.",
                           max_tokens=1100, temperature=0.45)
        if out and len(out.split()) >= min_words * 0.6:
            return out.strip()
    return fallback


def build_report(artifacts: dict, llm=None) -> str:
    meta = artifacts["profile"]["metadata"]
    profile = artifacts["profile"]
    clean = artifacts["cleaning"]
    eda = artifacts["eda"]
    text = artifacts.get("text", {})
    ml = artifacts.get("ml", {})
    ctx = artifacts["context"]
    name = artifacts["dataset_name"]
    target = ml.get("target", ctx.get("target"))
    task = ml.get("task_type", "analysis")

    L = []
    add = L.append

    # ---------------- Title block ----------------
    add(f"# Predictive Analytics Report — {name}\n")
    add(f"**Prepared:** {datetime.now():%B %d, %Y}  |  **Dataset:** `{name}`  |  "
        f"**Records analysed:** {meta['n_rows']:,}  |  **Fields:** {meta['n_cols']}  |  "
        f"**Objective:** {'Predict ' + str(target) if target else 'Exploratory analysis'} "
        f"({task})\n")
    add("\n---\n")

    # ---------------- Table of contents ----------------
    add("## Contents\n")
    add("1. Executive Summary\n2. Introduction & Objective\n3. The Data\n"
        "4. Methodology\n5. Exploratory Findings\n6. Text & Sentiment Analysis\n"
        "7. Predictive Modeling & Results\n8. Forecast & Business Impact\n"
        "9. Strategic Recommendations\n10. Risk Register\n11. Conclusion\n12. Technical Appendix\n")
    add("\n---\n")

    # ---------------- 1. Executive Summary ----------------
    add("## 1. Executive Summary\n")
    exec_facts = _exec_facts(meta, ml, eda, target, task)
    add(_llm_section(llm, "Executive Summary", exec_facts,
                     "C-suite executives", 160, _fallback_exec(meta, ml, eda, target, task)))
    add("")
    add("**Headline metrics**\n")
    add(_headline_table(meta, ml, eda))
    add("\n---\n")

    # ---------------- 2. Introduction ----------------
    add("## 2. Introduction & Objective\n")
    intro_facts = (f"Dataset '{name}' has {meta['n_rows']:,} rows and {meta['n_cols']} columns. "
                   f"Business context: {ctx.get('business_context')}. "
                   f"Prediction target: {target} ({task}). "
                   f"The EXACT column names are — numeric: {profile['numeric_columns'] or 'none'}; "
                   f"categorical: {profile['categorical_columns'] or 'none'}; "
                   f"text: {profile['text_columns'] or 'none'}; "
                   f"datetime: {profile['datetime_columns'] or 'none'}. "
                   f"Do NOT invent or assume any column that is not in these lists.")
    if ctx.get("external_context"):
        intro_facts += f" Verified external/domain context to weave in: {ctx['external_context']}"
    add(_llm_section(llm, "Introduction", intro_facts,
                     "a mixed business and technical audience", 130,
                     _fallback_intro(name, meta, ctx, target, task, profile)))
    add("\n---\n")

    # ---------------- 3. The Data ----------------
    add("## 3. The Data\n")
    add(f"The analysis is built on **{meta['n_rows']:,} records across {meta['n_cols']} fields** "
        f"({meta['memory_kb']} KB). At ingestion the dataset carried "
        f"**{meta['total_missing_cells']} missing cells ({meta['missing_pct_overall']}% of all values)** "
        f"and **{meta['duplicate_rows']} duplicate rows**.\n")
    add("\n**Column dictionary**\n")
    add(_column_table(profile))
    add("")
    add("**Data preparation actions taken**\n")
    for a in clean["actions"]:
        add(f"- {a}")
    add(f"\nAfter cleaning, the working dataset contains **{artifacts['clean_rows']:,} rows** "
        f"with **zero missing values**, ready for analysis and modeling.\n")
    add("\n---\n")

    # ---------------- 4. Methodology ----------------
    add("## 4. Methodology\n")
    add(_methodology(profile, ml, task))
    add("\n---\n")

    # ---------------- 5. EDA ----------------
    add("## 5. Exploratory Findings\n")
    eda_facts = _eda_facts(eda)
    add(_llm_section(llm, "Exploratory Findings", eda_facts,
                     "analysts and executives", 150, _fallback_eda(eda)))
    if eda.get("correlation_findings"):
        add("\n**Strongest correlations**\n")
        add("| Feature A | Feature B | Correlation (r) | Interpretation |")
        add("|---|---|---|---|")
        for p in eda["correlation_findings"][:6]:
            add(f"| {p['a']} | {p['b']} | {p['r']} | {_interpret_r(p['r'])} |")
    add("")
    _embed_charts(add, eda.get("charts", []))
    add("\n---\n")

    # ---------------- 6. Text analysis ----------------
    add("## 6. Text & Sentiment Analysis\n")
    if text.get("columns"):
        for col, r in text["columns"].items():
            add(f"### {col}\n")
            add(r["description"] + "\n")
            s = r.get("sentiment", {})
            if s:
                add(f"- **Sentiment:** {s.get('pct_positive',0)}% positive, "
                    f"{s.get('pct_negative',0)}% negative, {s.get('pct_neutral',0)}% neutral "
                    f"(mean compound {s.get('mean_compound',0)}).")
            if r.get("themes"):
                add("- **Themes:**")
                for t in r["themes"]:
                    add(f"  - {t['label']} — {t['share_pct']}% of entries")
            add("")
    else:
        add("No free-text columns were present in this dataset, so sentiment and topic "
            "modeling were not applicable.\n")
    add("\n---\n")

    # ---------------- 7. Modeling ----------------
    add("## 7. Predictive Modeling & Results\n")
    if ml and "results" in ml:
        model_facts = _ml_facts(ml)
        add(_llm_section(llm, "Modeling Results", model_facts,
                         "executives who need to trust the model", 150, _fallback_ml(ml)))
        add("\n**Model performance comparison**\n")
        add(_model_table(ml))
        add(f"\nThe best performer is **{ml['best_model']}**, trained on "
            f"{ml['train_rows']:,} records and validated on {ml['test_rows']:,} held-out records "
            f"across {ml['n_features']} engineered features.\n")
        if ml.get("feature_importance"):
            add("\n**Top predictive drivers**\n")
            add("| Rank | Feature | Importance | Share |")
            add("|---|---|---|---|")
            for i, d in enumerate(ml["feature_importance"][:8], 1):
                add(f"| {i} | {d['feature']} | {d['importance']} | {d['pct']}% |")
        add("")
        _embed_charts(add, ml.get("charts", []))
    else:
        add("Modeling was not performed (no suitable target variable was identified).\n")
    add("\n---\n")

    # ---------------- 8. Forecast ----------------
    add("## 8. Forecast & Business Impact\n")
    fc = ml.get("forecast", {}) if ml else {}
    add(_llm_section(llm, "Forecast & Business Impact", _forecast_facts(ml, fc),
                     "executives planning the next two quarters", 140,
                     _fallback_forecast(ml, fc)))
    add("\n---\n")

    # ---------------- 9. Recommendations ----------------
    add("## 9. Strategic Recommendations\n")
    add(_llm_section(llm, "Strategic Recommendations",
                     _exec_facts(meta, ml, eda, target, task) + " " + _eda_facts(eda),
                     "executives deciding where to act", 150,
                     _fallback_reco(ml, eda, target)))
    add("\n---\n")

    # ---------------- 10. Risk register ----------------
    add("## 10. Risk Register\n")
    add(_risk_register(meta, ml, eda))
    add("\n---\n")

    # ---------------- 11. Conclusion ----------------
    add("## 11. Conclusion\n")
    add(_llm_section(llm, "Conclusion", _exec_facts(meta, ml, eda, target, task),
                     "the executive sponsor", 120, _fallback_conclusion(meta, ml, target, task)))
    add("\n---\n")

    # ---------------- 12. Appendix ----------------
    add("## 12. Technical Appendix\n")
    add(_appendix(profile, ml, clean))

    return "\n".join(L)


# ======================= fact builders (real numbers) ======================= #
def _exec_facts(meta, ml, eda, target, task):
    f = (f"Rows={meta['n_rows']}, cols={meta['n_cols']}, missing%={meta['missing_pct_overall']}, "
         f"duplicates={meta['duplicate_rows']}. Target={target}, task={task}. ")
    if ml and ml.get("best_metrics"):
        bm = ml["best_metrics"]
        f += f"Best model={ml.get('best_model')} with metrics {bm}. "
    if eda.get("correlation_findings"):
        top = eda["correlation_findings"][0]
        f += f"Strongest correlation: {top['a']} vs {top['b']} r={top['r']}. "
    return f


def _eda_facts(eda):
    parts = []
    for p in eda.get("correlation_findings", [])[:5]:
        parts.append(f"{p['a']}~{p['b']} r={p['r']}")
    return "Top correlations: " + "; ".join(parts) if parts else "Limited numeric structure for correlation."


def _ml_facts(ml):
    rows = "; ".join(
        f"{r['model']}: " + ", ".join(f"{k}={v}" for k, v in r.items()
                                      if k in ("r2", "mae", "rmse", "accuracy", "f1", "precision", "recall", "cv_score"))
        for r in ml["results"])
    fi = ", ".join(f"{d['feature']}({d['pct']}%)" for d in ml.get("feature_importance", [])[:5])
    return (f"Task={ml['task_type']}, target={ml['target']}, features={ml['n_features']}, "
            f"train={ml['train_rows']}, test={ml['test_rows']}. Models -> {rows}. "
            f"Best={ml['best_model']}. Top drivers: {fi}.")


def _forecast_facts(ml, fc):
    if not ml:
        return "No model trained."
    if fc.get("projected_change_pct") is not None:
        return (f"Forecast: trend {fc.get('trend_per_period')}/period, next={fc.get('projected_next')}, "
                f"end-of-horizon={fc.get('projected_end')} vs last={fc.get('historical_last')} "
                f"({fc.get('projected_change_pct')}% change). Best model {ml.get('best_model')} "
                f"metrics {ml.get('best_metrics')}.")
    return (f"No temporal axis; predictions validated on {ml.get('test_rows')} held-out rows. "
            f"Best model {ml.get('best_model')} metrics {ml.get('best_metrics')}.")


# ======================= deterministic fallbacks ============================ #
def _fallback_exec(meta, ml, eda, target, task):
    s = (f"This analysis examines {meta['n_rows']:,} records across {meta['n_cols']} fields to "
         f"{'predict ' + str(target) if target else 'surface actionable patterns'}. ")
    if ml and ml.get("best_metrics"):
        bm = ml["best_metrics"]
        if task == "regression":
            s += (f"The strongest model, {ml['best_model']}, explains "
                  f"{round(bm.get('r2',0)*100,1)}% of variance in {target} (R²={bm.get('r2')}), with an "
                  f"average error of {bm.get('mae')} (MAE) and {bm.get('rmse')} (RMSE) on unseen data. ")
        else:
            s += (f"The strongest model, {ml['best_model']}, classifies {target} with "
                  f"{round(bm.get('accuracy',0)*100,1)}% accuracy and a weighted F1 of {bm.get('f1')} "
                  f"on unseen data. ")
    if eda.get("correlation_findings"):
        t = eda["correlation_findings"][0]
        s += (f"The data shows a {_interpret_r(t['r']).lower()} between {t['a']} and {t['b']} "
              f"(r={t['r']}), the single most important numeric relationship to exploit. ")
    s += (f"The dataset entered the pipeline with {meta['missing_pct_overall']}% missing values and "
          f"{meta['duplicate_rows']} duplicates, all resolved before modeling.")
    return s


def _fallback_intro(name, meta, ctx, target, task, profile):
    return (f"This report answers a single question: **what drives {target}, and what will it do next?** "
            f"It is based on the `{name}` dataset — {meta['n_rows']:,} records spanning {meta['n_cols']} fields "
            f"({len(profile['numeric_columns'])} numeric, {len(profile['categorical_columns'])} categorical, "
            f"{len(profile['text_columns'])} text, {len(profile['datetime_columns'])} datetime). "
            f"The business context guiding the work is: {ctx.get('business_context')}. "
            f"We profile the data, clean it, explore its structure, model {target} as a {task} problem, "
            f"and translate the results into forward-looking recommendations. Each section below moves from "
            f"raw evidence to decision, so a reader can stop at the Executive Summary or drill all the way "
            f"into the technical appendix.")


def _fallback_eda(eda):
    if not eda.get("correlation_findings"):
        return ("The numeric structure of this dataset is limited, so correlation analysis yields few strong "
                "linear relationships. The distribution and outlier charts below characterise each field's "
                "spread and the share of extreme values that were treated during cleaning.")
    lines = []
    for p in eda["correlation_findings"][:4]:
        lines.append(f"{p['a']} and {p['b']} move together with r={p['r']} ({_interpret_r(p['r']).lower()})")
    return ("Exploring the numeric structure surfaces several relationships worth acting on: "
            + "; ".join(lines) + ". These correlations directly informed which features were prioritised in "
            "modeling. The charts below show the full correlation matrix, the distribution of each numeric "
            "field, and the outlier profile that justified the capping decisions made during cleaning.")


def _fallback_ml(ml):
    bm = ml["best_metrics"]
    if ml["task_type"] == "regression":
        body = (f"Three-plus algorithms were trained and cross-validated to predict {ml['target']}. "
                f"{ml['best_model']} won, achieving R²={bm.get('r2')} (it explains "
                f"{round(bm.get('r2',0)*100,1)}% of the variation), MAE={bm.get('mae')} and RMSE={bm.get('rmse')} "
                f"on {ml['test_rows']:,} held-out records it never saw in training. ")
    else:
        body = (f"Multiple classifiers were trained and cross-validated to predict {ml['target']}. "
                f"{ml['best_model']} won with accuracy={bm.get('accuracy')}, F1={bm.get('f1')}, "
                f"precision={bm.get('precision')} and recall={bm.get('recall')} on {ml['test_rows']:,} "
                f"held-out records. ")
    if ml.get("feature_importance"):
        top = ml["feature_importance"][:3]
        body += ("The model's decisions are driven primarily by "
                 + ", ".join(f"{d['feature']} ({d['pct']}%)" for d in top)
                 + ", which together account for "
                 + f"{round(sum(d['pct'] for d in top),1)}% of predictive power.")
    return body


def _fallback_forecast(ml, fc):
    if not ml:
        return "No predictive model was trained, so no forecast is available."
    if fc.get("projected_change_pct") is not None:
        direction = "increase" if fc["projected_change_pct"] >= 0 else "decline"
        return (f"Projecting the historical trend forward six periods, {ml['target']} is expected to {direction} "
                f"from a recent level of {fc['historical_last']} to {fc['projected_end']} — a "
                f"{abs(fc['projected_change_pct'])}% {direction}, moving at roughly {fc['trend_per_period']} "
                f"per period. The immediate next-period estimate is {fc['projected_next']}. Because the "
                f"underlying model carries the error profile reported above, this trajectory should be treated "
                f"as a central estimate and re-validated as new data arrives.")
    return (f"This dataset has no time axis, so the model produces point-in-time predictions rather than a "
            f"trend line. Its reliability is established on {ml['test_rows']:,} held-out records, where it "
            f"achieved {ml.get('best_metrics')}. To enable true forecasting, capture a timestamp on each record.")


def _fallback_reco(ml, eda, target):
    recs = []
    if ml and ml.get("feature_importance"):
        top = ml["feature_importance"][0]
        recs.append(f"**Act on the dominant driver.** {top['feature']} accounts for {top['pct']}% of the model's "
                    f"predictive power — the highest-leverage variable to influence {target}.")
    if eda.get("correlation_findings"):
        p = eda["correlation_findings"][0]
        recs.append(f"**Exploit the {p['a']}–{p['b']} relationship (r={p['r']}).** Coordinated changes across "
                    f"these two levers will move {target} most efficiently.")
    if ml and ml.get("best_metrics"):
        recs.append(f"**Operationalise {ml['best_model']}.** With validated accuracy on held-out data, it is "
                    f"ready to score new records; embed it in planning and review its metrics monthly.")
    recs.append("**Close data gaps.** Capture timestamps and reduce missingness to unlock time-series "
                "forecasting and tighten model error in the next iteration.")
    return "\n\n".join(recs)


def _fallback_conclusion(meta, ml, target, task):
    s = (f"Across {meta['n_rows']:,} records, this analysis converts raw data into a validated, deployable view "
         f"of {target}. ")
    if ml and ml.get("best_metrics"):
        s += (f"The {ml['best_model']} model is the recommended production choice, with the performance reported "
              f"above on data it never saw during training. ")
    s += ("The cleaned dataset and ML-ready matrices accompany this report, so the findings are fully "
          "reproducible and the model can be retrained on a regular cadence as fresh data lands.")
    return s


# ======================= table / formatting helpers ========================= #
def _headline_table(meta, ml, eda):
    rows = [("Records analysed", f"{meta['n_rows']:,}"),
            ("Fields", str(meta['n_cols'])),
            ("Data completeness", f"{round(100 - meta['missing_pct_overall'],2)}%")]
    if ml and ml.get("best_metrics"):
        bm = ml["best_metrics"]
        rows.append(("Best model", ml["best_model"]))
        if ml["task_type"] == "regression":
            rows += [("R² (test)", str(bm.get("r2"))), ("MAE", str(bm.get("mae"))),
                     ("RMSE", str(bm.get("rmse")))]
        else:
            rows += [("Accuracy", str(bm.get("accuracy"))), ("F1 (weighted)", str(bm.get("f1")))]
    if eda.get("correlation_findings"):
        t = eda["correlation_findings"][0]
        rows.append(("Top correlation", f"{t['a']}↔{t['b']} (r={t['r']})"))
    out = ["| Metric | Value |", "|---|---|"]
    out += [f"| {k} | {v} |" for k, v in rows]
    return "\n".join(out)


def _column_table(profile):
    out = ["| Column | Role | Missing % | Definition |", "|---|---|---|---|"]
    for c, role in profile["roles"].items():
        miss = profile["missing_values"].get(c, {}).get("pct", 0)
        d = profile["column_definitions"].get(c, "")
        out.append(f"| {c} | {role} | {miss}% | {d} |")
    return "\n".join(out)


def _model_table(ml):
    task = ml["task_type"]
    if task == "regression":
        out = ["| Model | R² | MAE | RMSE | CV score |", "|---|---|---|---|---|"]
        for r in ml["results"]:
            out.append(f"| {r['model']} | {r.get('r2')} | {r.get('mae')} | {r.get('rmse')} | {r.get('cv_score')} |")
    else:
        out = ["| Model | Accuracy | F1 | Precision | Recall | CV score |", "|---|---|---|---|---|---|"]
        for r in ml["results"]:
            out.append(f"| {r['model']} | {r.get('accuracy')} | {r.get('f1')} | {r.get('precision')} "
                       f"| {r.get('recall')} | {r.get('cv_score')} |")
    return "\n".join(out)


def _methodology(profile, ml, task):
    s = ("The pipeline runs in seven deterministic stages, each producing artifacts the next stage consumes:\n\n"
         "1. **Profiling** — every column is classified (numeric, categorical, text, datetime, identifier) and "
         "its distribution, missingness and ranges are computed.\n"
         "2. **Cleaning** — missing values are imputed (median for numeric, mode for categorical), duplicates "
         "removed, datetimes parsed, and outliers capped using the 1.5×IQR rule.\n"
         "3. **Exploratory analysis** — correlation matrices, distributions, outlier and category charts are "
         "rendered from the cleaned data.\n"
         "4. **Text analysis** — free-text columns are scored for sentiment (VADER) and clustered into themes "
         "(TF-IDF + K-Means) so they become usable categorical signal.\n"
         "5. **Feature engineering** — numeric features are standardized and categoricals one-hot encoded inside "
         "a leakage-safe pipeline fitted only on the training split.\n")
    if ml and "results" in ml:
        names = ", ".join(r["model"] for r in ml["results"])
        s += (f"6. **Modeling** — the target was framed as a **{task}** problem; {names} were trained with "
              f"k-fold cross-validation and grid-search hyperparameter tuning on {ml['train_rows']:,} rows.\n"
              f"7. **Evaluation & forecast** — models were scored on a held-out {ml['test_rows']:,}-row test set, "
              f"feature importance extracted, and a forward projection produced.\n")
    else:
        s += "6. **Modeling** — skipped (no suitable target).\n7. **Reporting** — findings compiled.\n"
    return s


def _interpret_r(r):
    a = abs(r)
    strength = ("very strong" if a >= 0.8 else "strong" if a >= 0.6 else "moderate"
                if a >= 0.4 else "weak" if a >= 0.2 else "negligible")
    direction = "positive" if r >= 0 else "negative"
    return f"{strength.capitalize()} {direction} relationship"


def _risk_register(meta, ml, eda):
    rows = [("Data completeness",
             f"{meta['missing_pct_overall']}% of cells were missing at ingestion",
             "Medium" if meta['missing_pct_overall'] > 5 else "Low",
             "Imputation applied; monitor source systems to reduce gaps")]
    if ml and ml.get("best_metrics"):
        bm = ml["best_metrics"]
        if ml["task_type"] == "regression" and bm.get("r2", 0) < 0.6:
            rows.append(("Model accuracy", f"Best R² is only {bm.get('r2')}", "High",
                         "Collect more features / records before relying on point forecasts"))
        elif ml["task_type"] == "classification" and bm.get("f1", 0) < 0.7:
            rows.append(("Model accuracy", f"Best F1 is only {bm.get('f1')}", "High",
                         "Address class imbalance and enrich features"))
        else:
            rows.append(("Model drift", "Performance measured on current data only", "Medium",
                         "Re-validate metrics monthly; retrain on a schedule"))
    if not eda.get("correlation_findings"):
        rows.append(("Weak signal", "Few strong numeric correlations detected", "Medium",
                     "Engineer richer features or acquire additional data sources"))
    out = ["| Risk | Evidence | Severity | Mitigation |", "|---|---|---|---|"]
    out += [f"| {a} | {b} | {c} | {d} |" for a, b, c, d in rows]
    return "\n".join(out)


def _appendix(profile, ml, clean):
    s = "**Dataset role breakdown**\n\n"
    s += (f"- Numeric: {len(profile['numeric_columns'])} — {profile['numeric_columns']}\n"
          f"- Categorical: {len(profile['categorical_columns'])} — {profile['categorical_columns']}\n"
          f"- Text: {len(profile['text_columns'])} — {profile['text_columns']}\n"
          f"- Datetime: {len(profile['datetime_columns'])} — {profile['datetime_columns']}\n\n")
    if ml and ml.get("best_metrics"):
        bp = ml["best_metrics"].get("best_params", {})
        s += f"**Best model hyperparameters ({ml['best_model']}):** {bp or 'defaults'}\n\n"
    s += "**Deliverables generated alongside this report:**\n\n"
    s += ("- Cleaned dataset (CSV)\n- ML-ready training matrix (CSV)\n- ML-ready test matrix (CSV)\n"
          "- All charts (PNG)\n- This report (Markdown + PDF)\n")
    return s


def _compress_for_pdf(png_path: str, max_width: int = 1000, quality: int = 82) -> str:
    """PyMuPDF stores PNGs uncompressed (huge PDFs). Convert to a capped-width
    JPEG so the embedded image keeps DCT compression. Returns the JPEG path
    (falls back to the original PNG if Pillow is unavailable)."""
    try:
        from PIL import Image
        im = Image.open(png_path).convert("RGB")
        w, h = im.size
        if w > max_width:
            im = im.resize((max_width, int(h * max_width / w)))
        jpg_path = os.path.splitext(png_path)[0] + "_pdf.jpg"
        im.save(jpg_path, "JPEG", quality=quality, optimize=True)
        return jpg_path
    except Exception:
        return png_path


def _embed_charts(add, charts):
    for c in charts:
        if c and os.path.exists(c["path"]):
            img = _compress_for_pdf(c["path"])
            add(f"\n**{c['title']}**\n")
            add(f"![{c['title']}]({os.path.abspath(img)})")
            add(f"*{c['caption']}*\n")


# ============================== PDF rendering =============================== #
def render_pdf(markdown_text: str, pdf_path: str) -> str | None:
    try:
        from markdown_pdf import MarkdownPdf, Section
        pdf = MarkdownPdf(toc_level=2)
        pdf.add_section(Section(markdown_text, root="/"))
        pdf.meta["title"] = "Predictive Analytics Report"
        pdf.save(pdf_path)
        return pdf_path
    except Exception as e:
        print(f"[report] PDF rendering failed: {e}")
        return None
