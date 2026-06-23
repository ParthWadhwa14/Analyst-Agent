"""
Machine learning stage.

Two entry points share one leakage-safe core:
  * run_ml(...)            -> deterministic default model set (the "algorithm").
  * run_ml_with_specs(...) -> trains EXACTLY the models + hyperparameter grids an
                              LLM agent chose (the "agentic" path).

Every number is computed from the real data; the agent only chooses *what* to
try, never *what the result is*.
"""

from __future__ import annotations

import os
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge, Lasso, LogisticRegression
from sklearn.ensemble import (RandomForestRegressor, GradientBoostingRegressor, ExtraTreesRegressor,
                              RandomForestClassifier, GradientBoostingClassifier, ExtraTreesClassifier)
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.neighbors import KNeighborsRegressor, KNeighborsClassifier
from sklearn.svm import SVR, SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (r2_score, mean_absolute_error, mean_squared_error,
                             accuracy_score, f1_score, precision_score, recall_score,
                             confusion_matrix)

ACCENT = "#2563eb"
_TARGET_HINTS = ("target", "label", "sales", "revenue", "price", "churn", "outcome",
                 "result", "score", "profit", "demand", "y", "class", "status")

# Names the agent can request, mapped to estimator factories (sensible defaults baked in).
REG_MODELS = {
    "LinearRegression": lambda: LinearRegression(),
    "Ridge": lambda: Ridge(),
    "Lasso": lambda: Lasso(),
    "RandomForest": lambda: RandomForestRegressor(random_state=42),
    "GradientBoosting": lambda: GradientBoostingRegressor(random_state=42),
    "ExtraTrees": lambda: ExtraTreesRegressor(random_state=42),
    "DecisionTree": lambda: DecisionTreeRegressor(random_state=42),
    "KNN": lambda: KNeighborsRegressor(),
    "SVR": lambda: SVR(),
}
CLF_MODELS = {
    "LogisticRegression": lambda: LogisticRegression(max_iter=1000),
    "RandomForest": lambda: RandomForestClassifier(random_state=42),
    "GradientBoosting": lambda: GradientBoostingClassifier(random_state=42),
    "ExtraTrees": lambda: ExtraTreesClassifier(random_state=42),
    "DecisionTree": lambda: DecisionTreeClassifier(random_state=42),
    "KNN": lambda: KNeighborsClassifier(),
    "SVC": lambda: SVC(probability=False),
    "GaussianNB": lambda: GaussianNB(),
}


# =============================== detection ================================== #
def detect_target(df, profile, requested):
    cols = list(df.columns)
    if requested and requested in cols:
        return requested
    if requested and "auto" not in (requested or "").lower():
        for c in cols:
            if requested.lower().strip() == c.lower().strip():
                return c
    for c in cols:
        if any(h == c.lower() for h in _TARGET_HINTS) or any(h in c.lower() for h in _TARGET_HINTS):
            if profile["roles"].get(c) in ("numeric", "categorical", "boolean"):
                return c
    for c in reversed(cols):
        if profile["roles"].get(c) in ("numeric", "categorical", "boolean"):
            return c
    return None


def infer_task_type(df, target):
    s = df[target]
    if pd.api.types.is_numeric_dtype(s):
        nun = s.nunique()
        if nun <= 10 and nun / max(len(s), 1) < 0.05:
            return "classification"
        return "regression"
    return "classification"


# =============================== design ===================================== #
def build_design(df, profile, target, processed_dir, dataset_name):
    """Build the leakage-safe design matrix and export ML-ready CSVs.
    Returns everything the training loop needs."""
    task = infer_task_type(df, target)
    work = df.dropna(subset=[target]).copy()

    drop_roles = {"identifier", "text", "datetime"}
    feature_cols = [c for c in work.columns
                    if c != target and profile["roles"].get(c) not in drop_roles]
    if not feature_cols:
        feature_cols = [c for c in work.columns if c != target]

    X = work[feature_cols].copy()
    y = work[target].copy()
    num_features = [c for c in feature_cols if pd.api.types.is_numeric_dtype(X[c])]
    cat_features = [c for c in feature_cols if c not in num_features]

    target_classes = None
    if task == "classification":
        y = y.astype(str)
        target_classes = sorted(y.unique().tolist())

    pre = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                          ("sc", StandardScaler())]), num_features),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore"))]), cat_features),
    ], remainder="drop")

    stratify = y if (task == "classification" and y.value_counts().min() >= 2) else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=stratify)

    pre.fit(X_train)
    feat_names = _feature_names(pre, num_features, cat_features)
    Xtr = _to_df(pre.transform(X_train), feat_names); Xtr[target] = y_train.values
    Xte = _to_df(pre.transform(X_test), feat_names); Xte[target] = y_test.values
    os.makedirs(processed_dir, exist_ok=True)
    ml_train_path = os.path.join(processed_dir, f"{dataset_name}_ml_train.csv")
    ml_test_path = os.path.join(processed_dir, f"{dataset_name}_ml_test.csv")
    Xtr.to_csv(ml_train_path, index=False); Xte.to_csv(ml_test_path, index=False)

    return {
        "task": task, "target": target, "pre": pre,
        "X_train": X_train, "X_test": X_test, "y_train": y_train, "y_test": y_test,
        "feature_cols": feature_cols, "feat_names": feat_names,
        "num_features": num_features, "cat_features": cat_features,
        "target_classes": target_classes,
        "ml_train_path": ml_train_path, "ml_test_path": ml_test_path,
        "class_balance": (y.value_counts(normalize=True).round(3).to_dict()
                          if task == "classification" else None),
    }


# =========================== candidate builders ============================= #
def default_candidates(task):
    if task == "regression":
        return {
            "Linear Regression": (LinearRegression(), {}),
            "Ridge Regression": (Ridge(), {"model__alpha": [0.1, 1.0, 10.0]}),
            "Random Forest": (RandomForestRegressor(random_state=42),
                              {"model__n_estimators": [200], "model__max_depth": [None, 10]}),
            "Gradient Boosting": (GradientBoostingRegressor(random_state=42),
                                  {"model__n_estimators": [150], "model__max_depth": [2, 3]}),
        }
    return {
        "Logistic Regression": (LogisticRegression(max_iter=1000), {"model__C": [0.1, 1.0, 10.0]}),
        "Random Forest": (RandomForestClassifier(random_state=42),
                          {"model__n_estimators": [200], "model__max_depth": [None, 10]}),
        "Gradient Boosting": (GradientBoostingClassifier(random_state=42),
                              {"model__n_estimators": [150], "model__max_depth": [2, 3]}),
    }


def specs_to_candidates(specs, task):
    """Convert an agent's JSON model spec into (estimator, param_grid) candidates.

    specs = [{"name": "RandomForest", "params": {"n_estimators": [100,300], "max_depth": [5,10]}}, ...]
    List-valued params become a grid; scalar params are fixed on the estimator.
    Unknown model names are skipped. Returns {} if nothing valid (caller falls back).
    """
    registry = REG_MODELS if task == "regression" else CLF_MODELS
    candidates, used = {}, set()
    for spec in (specs or []):
        try:
            name = spec.get("name") or spec.get("model")
            if not name or name not in registry:
                continue
            est = registry[name]()
            params = spec.get("params") or spec.get("hyperparameters") or {}
            grid, fixed = {}, {}
            for k, v in params.items():
                if isinstance(v, (list, tuple)) and len(v) > 0:
                    grid[f"model__{k}"] = list(v)
                else:
                    fixed[k] = v
            if fixed:
                try:
                    est.set_params(**fixed)
                except Exception:
                    pass
            label = name
            i = 2
            while label in used:
                label = f"{name} #{i}"; i += 1
            used.add(label)
            candidates[label] = (est, grid)
        except Exception:
            continue
    return candidates


# =============================== training =================================== #
def train_candidates(candidates, design):
    task = design["task"]
    X_train, X_test = design["X_train"], design["X_test"]
    y_train, y_test = design["y_train"], design["y_test"]
    pre = design["pre"]
    scoring = "r2" if task == "regression" else "f1_weighted"
    cv = min(5, _safe_cv(y_train, task))
    results, best = [], None

    for name, (est, grid) in candidates.items():
        pipe = Pipeline([("pre", pre), ("model", est)])
        try:
            if grid:
                gs = GridSearchCV(pipe, grid, cv=cv, scoring=scoring, n_jobs=-1)
                gs.fit(X_train, y_train)
                fitted, params, cv_score = gs.best_estimator_, gs.best_params_, float(gs.best_score_)
            else:
                cvs = cross_val_score(pipe, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)
                pipe.fit(X_train, y_train)
                fitted, params, cv_score = pipe, {}, float(cvs.mean())
        except Exception as e:
            print(f"[ml] {name} failed: {e}")
            continue
        pred = fitted.predict(X_test)
        metrics = _metrics(task, y_test, pred)
        metrics["cv_score"] = round(cv_score, 4)
        metrics["best_params"] = {k.replace("model__", ""): v for k, v in params.items()}
        results.append({"model": name, **metrics})
        key = metrics["r2"] if task == "regression" else metrics["f1"]
        if best is None or key > best["_key"]:
            best = {"name": name, "estimator": fitted, "pred": pred, "_key": key, "metrics": metrics}
    return results, best


def _finalize(design, results, best, charts_dir, df, profile):
    if best is None:
        return {"error": "No model could be trained on this dataset."}
    task = design["task"]
    importances = _feature_importance(best["estimator"], design["feat_names"])
    charts = [_chart_model_comparison(results, task, charts_dir)]
    if importances:
        charts.append(_chart_importance(importances, charts_dir))
    if task == "regression":
        charts.append(_chart_pred_actual(design["y_test"], best["pred"], charts_dir))
        charts.append(_chart_residuals(design["y_test"], best["pred"], charts_dir))
    else:
        charts.append(_chart_confusion(design["y_test"], best["pred"], design["target_classes"], charts_dir))
    forecast = _build_forecast(df, profile, design["target"], task, best, charts_dir)
    if forecast.get("chart"):
        charts.append(forecast["chart"])
    return {
        "task_type": task, "target": design["target"],
        "n_features": len(design["feat_names"]), "feature_columns": design["feature_cols"],
        "train_rows": int(len(design["X_train"])), "test_rows": int(len(design["X_test"])),
        "results": sorted(results, key=lambda r: r.get("r2", r.get("f1", 0)), reverse=True),
        "best_model": best["name"], "best_metrics": best["metrics"],
        "feature_importance": importances,
        "forecast": {k: v for k, v in forecast.items() if k != "chart"},
        "charts": [c for c in charts if c],
        "ml_train_path": design["ml_train_path"], "ml_test_path": design["ml_test_path"],
        "target_classes": design["target_classes"],
    }


def run_ml(df, profile, target, charts_dir, processed_dir, dataset_name):
    """Deterministic default path."""
    os.makedirs(charts_dir, exist_ok=True)
    design = build_design(df, profile, target, processed_dir, dataset_name)
    results, best = train_candidates(default_candidates(design["task"]), design)
    out = _finalize(design, results, best, charts_dir, df, profile)
    out["model_selection"] = "default algorithm set"
    return out


def run_ml_with_specs(df, profile, target, specs, charts_dir, processed_dir, dataset_name):
    """Agentic path: trains exactly the models/grids the LLM chose."""
    os.makedirs(charts_dir, exist_ok=True)
    design = build_design(df, profile, target, processed_dir, dataset_name)
    candidates = specs_to_candidates(specs, design["task"])
    selection = "agent-selected models"
    if not candidates:
        candidates = default_candidates(design["task"])
        selection = "default set (agent spec was empty/invalid)"
    results, best = train_candidates(candidates, design)
    out = _finalize(design, results, best, charts_dir, df, profile)
    out["model_selection"] = selection
    return out


# ============================== helpers ===================================== #
def _safe_cv(y, task):
    if task == "classification":
        return max(2, min(5, int(y.value_counts().min())))
    return 5


def _metrics(task, y_true, pred):
    if task == "regression":
        mse = mean_squared_error(y_true, pred)
        return {"r2": round(float(r2_score(y_true, pred)), 4),
                "mae": round(float(mean_absolute_error(y_true, pred)), 4),
                "rmse": round(float(np.sqrt(mse)), 4), "mse": round(float(mse), 4)}
    return {"accuracy": round(float(accuracy_score(y_true, pred)), 4),
            "f1": round(float(f1_score(y_true, pred, average="weighted", zero_division=0)), 4),
            "precision": round(float(precision_score(y_true, pred, average="weighted", zero_division=0)), 4),
            "recall": round(float(recall_score(y_true, pred, average="weighted", zero_division=0)), 4)}


def _feature_names(pre, num_features, cat_features):
    names = list(num_features)
    if cat_features:
        try:
            oh = pre.named_transformers_["cat"].named_steps["oh"]
            names += list(oh.get_feature_names_out(cat_features))
        except Exception:
            names += cat_features
    return names


def _to_df(arr, names):
    try:
        arr = arr.toarray()
    except Exception:
        pass
    arr = np.asarray(arr)
    if arr.shape[1] != len(names):
        names = [f"f{i}" for i in range(arr.shape[1])]
    return pd.DataFrame(arr, columns=names)


def _feature_importance(estimator, feat_names):
    model = estimator.named_steps.get("model")
    vals = None
    if hasattr(model, "feature_importances_"):
        vals = model.feature_importances_
    elif hasattr(model, "coef_"):
        coef = np.asarray(model.coef_)
        vals = np.abs(coef).mean(axis=0) if coef.ndim > 1 else np.abs(coef)
    if vals is None:
        return []
    n = min(len(vals), len(feat_names))
    pairs = sorted(zip(feat_names[:n], vals[:n]), key=lambda x: x[1], reverse=True)[:12]
    total = sum(abs(v) for _, v in pairs) or 1.0
    return [{"feature": f, "importance": round(float(v), 4),
             "pct": round(100 * abs(v) / total, 1)} for f, v in pairs]


# =============================== charts ===================================== #
def _save(fig, charts_dir, name, title, caption):
    path = os.path.join(charts_dir, name)
    fig.savefig(path, bbox_inches="tight"); plt.close(fig)
    return {"path": path, "title": title, "caption": caption}


def _chart_model_comparison(results, task, charts_dir):
    if not results:
        return None
    names = [r["model"] for r in results]
    metric = "r2" if task == "regression" else "f1"
    vals = [r[metric] for r in results]
    fig, ax = plt.subplots(figsize=(7, max(3, 0.5 * len(names) + 1)))
    sns.barplot(x=vals, y=names, ax=ax, color=ACCENT)
    for i, v in enumerate(vals):
        ax.text(v, i, f" {v:.3f}", va="center")
    ax.set_title(f"Model comparison ({metric.upper()})", fontweight="bold")
    ax.set_xlabel(metric.upper())
    return _save(fig, charts_dir, "model_comparison.png", "Model Comparison",
                 f"Held-out {metric.upper()} for every trained model.")


def _chart_importance(importances, charts_dir):
    feats = [d["feature"] for d in importances][::-1]
    vals = [d["importance"] for d in importances][::-1]
    fig, ax = plt.subplots(figsize=(7, max(4, 0.4 * len(feats))))
    sns.barplot(x=vals, y=feats, ax=ax, color="#16a34a")
    ax.set_title("Feature importance (best model)", fontweight="bold")
    ax.set_xlabel("importance")
    return _save(fig, charts_dir, "feature_importance.png", "Feature Importance",
                 "Relative contribution of each feature to the best model's predictions.")


def _chart_pred_actual(y_true, pred, charts_dir):
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(y_true, pred, alpha=0.5, color=ACCENT, edgecolor="white", s=35)
    lo, hi = min(np.min(y_true), np.min(pred)), max(np.max(y_true), np.max(pred))
    ax.plot([lo, hi], [lo, hi], "--", color="red", lw=1.5)
    ax.set_xlabel("Actual"); ax.set_ylabel("Predicted")
    ax.set_title("Predicted vs Actual", fontweight="bold")
    return _save(fig, charts_dir, "pred_vs_actual.png", "Predicted vs Actual",
                 "Closer to the red diagonal = more accurate predictions.")


def _chart_residuals(y_true, pred, charts_dir):
    resid = np.asarray(y_true) - np.asarray(pred)
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.histplot(resid, kde=True, ax=ax, color="#f59e0b")
    ax.axvline(0, color="red", ls="--")
    ax.set_title("Residual distribution", fontweight="bold")
    ax.set_xlabel("residual (actual - predicted)")
    return _save(fig, charts_dir, "residuals.png", "Residuals",
                 "Errors centred on zero with no skew indicate an unbiased model.")


def _chart_confusion(y_true, pred, classes, charts_dir):
    cm = confusion_matrix(y_true, pred, labels=classes)
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=classes, yticklabels=classes, ax=ax)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_title("Confusion matrix", fontweight="bold")
    return _save(fig, charts_dir, "confusion_matrix.png", "Confusion Matrix",
                 "Counts of correct (diagonal) vs incorrect classifications.")


def _build_forecast(df, profile, target, task, best, charts_dir):
    out = {}
    dt_cols = [c for c in profile.get("datetime_columns", []) if c in df.columns]
    if task == "regression" and dt_cols:
        dcol = dt_cols[0]
        ts = df[[dcol, target]].dropna().copy()
        ts[dcol] = pd.to_datetime(ts[dcol], errors="coerce")
        ts = ts.dropna().sort_values(dcol)
        monthly = ts.groupby(pd.Grouper(key=dcol, freq="ME"))[target].mean().dropna()
        if len(monthly) >= 4:
            x = np.arange(len(monthly)); coef = np.polyfit(x, monthly.values, 1)
            horizon = 6; fx = np.arange(len(monthly) + horizon); fy = np.polyval(coef, fx)
            future_idx = pd.date_range(monthly.index[-1], periods=horizon + 1, freq="ME")[1:]
            fig, ax = plt.subplots(figsize=(9, 4))
            ax.plot(monthly.index, monthly.values, marker="o", label="historical", color=ACCENT)
            ax.plot(future_idx, fy[-horizon:], marker="o", ls="--", color="red", label="forecast")
            ax.set_title(f"{target}: 6-period forecast", fontweight="bold"); ax.legend()
            out["chart"] = _save(fig, charts_dir, "forecast.png", "Forecast",
                                 f"Trend-based 6-period forward projection of {target}.")
            out["trend_per_period"] = round(float(coef[0]), 4)
            out["projected_next"] = round(float(fy[len(monthly)]), 4)
            out["projected_end"] = round(float(fy[-1]), 4)
            out["historical_last"] = round(float(monthly.values[-1]), 4)
            change = (out["projected_end"] - out["historical_last"]) / (abs(out["historical_last"]) + 1e-9) * 100
            out["projected_change_pct"] = round(float(change), 1)
    if "chart" not in out:
        out["note"] = ("No temporal axis available for time-series forecasting; predictions are "
                       "point-in-time estimates validated on the held-out test set.")
    return out
