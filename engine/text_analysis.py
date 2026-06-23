"""
Unstructured text analysis: VADER sentiment + TF-IDF/KMeans thematic clustering,
with an optional LLM-written description of each text column. Designed to
*compress* free text into a few categorical themes so downstream ML stays lean.
"""

from __future__ import annotations

import re
import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans


def _get_sentiment():
    try:
        import nltk
        from nltk.sentiment import SentimentIntensityAnalyzer
        try:
            return SentimentIntensityAnalyzer()
        except LookupError:
            nltk.download("vader_lexicon", quiet=True)
            return SentimentIntensityAnalyzer()
    except Exception:
        return None


def analyze_text(df: pd.DataFrame, text_cols: list, llm=None) -> dict:
    if not text_cols:
        return {"columns": {}, "summary": "No free-text columns detected in this dataset."}

    sia = _get_sentiment()
    results = {}

    for col in text_cols:
        series = df[col].dropna().astype(str)
        if series.empty:
            continue

        # sentiment
        sentiment = {}
        if sia is not None:
            scores = series.sample(min(len(series), 2000), random_state=0).apply(
                lambda t: sia.polarity_scores(t)["compound"])
            sentiment = {
                "mean_compound": round(float(scores.mean()), 3),
                "pct_positive": round(float((scores > 0.05).mean() * 100), 1),
                "pct_negative": round(float((scores < -0.05).mean() * 100), 1),
                "pct_neutral": round(float(((scores >= -0.05) & (scores <= 0.05)).mean() * 100), 1),
            }

        # thematic clustering
        themes = _cluster_themes(series)

        # optional LLM description
        description = ""
        if llm is not None and llm.available:
            sample = " | ".join(series.sample(min(len(series), 12), random_state=1).tolist())[:1500]
            description = llm.complete(
                prompt=(f"Column name: '{col}'. Sample values: {sample}\n\n"
                        f"In 2-3 sentences, describe what this text column represents and what "
                        f"business signal it carries. Be concrete and concise."),
                system="You are an NLP data scientist describing dataset columns precisely.",
                max_tokens=180, temperature=0.3,
            ) or ""
        if not description:
            description = f"Free-text field '{col}' with {series.nunique()} distinct entries."

        results[col] = {"description": description.strip(),
                        "sentiment": sentiment, "themes": themes,
                        "n_entries": int(len(series))}

    return {"columns": results, "summary": _overall_summary(results)}


def _cluster_themes(series: pd.Series, n_themes: int = 4) -> list:
    docs = series.tolist()
    if len(set(docs)) < n_themes + 1:
        # too few distinct values to cluster -> just report top values
        vc = series.value_counts().head(n_themes)
        return [{"label": str(k), "share_pct": round(100 * v / len(series), 1), "keywords": []}
                for k, v in vc.items()]
    try:
        vec = TfidfVectorizer(max_features=400, stop_words="english", ngram_range=(1, 2))
        X = vec.fit_transform(docs)
        k = min(n_themes, X.shape[0] - 1)
        km = KMeans(n_clusters=k, random_state=0, n_init=10)
        labels = km.fit_predict(X)
        terms = np.array(vec.get_feature_names_out())
        out = []
        for c in range(k):
            centroid = km.cluster_centers_[c]
            top_idx = centroid.argsort()[::-1][:5]
            keywords = [terms[i] for i in top_idx]
            share = round(100 * float((labels == c).mean()), 1)
            out.append({"label": f"Theme {c+1}: {', '.join(keywords[:3])}",
                        "share_pct": share, "keywords": keywords})
        out.sort(key=lambda t: t["share_pct"], reverse=True)
        return out
    except Exception:
        return []


def _overall_summary(results: dict) -> str:
    if not results:
        return "No text columns analysed."
    parts = []
    for col, r in results.items():
        s = r.get("sentiment", {})
        if s:
            parts.append(f"'{col}': {s.get('pct_positive',0)}% positive / "
                         f"{s.get('pct_negative',0)}% negative sentiment, "
                         f"{len(r.get('themes',[]))} themes.")
        else:
            parts.append(f"'{col}': {len(r.get('themes',[]))} themes.")
    return " ".join(parts)
