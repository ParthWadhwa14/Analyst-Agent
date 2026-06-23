"""
Shared workspace for the agentic flow.

Granular tools each do one real computation step and persist their artifacts to a
per-dataset run directory (state.json + CSVs + charts). This keeps the agent's
LLM context small (it passes only the dataset path around) while every result is
real and recoverable by the next tool / the final report compiler.
"""

from __future__ import annotations

import os
import json
import pandas as pd

BASE = "data/processed"
_ACTIVE = os.path.join(BASE, ".active_run.json")


def _atomic_write_json(path: str, obj: dict) -> None:
    """Write JSON via a temp file + os.replace so readers never see a partial /
    interleaved file (prevents 'Extra data' corruption)."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2, default=str)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def set_active(dataset_path: str, business_context: str = "", requested_target: str = "") -> None:
    """Pin the dataset for the current run so tools can recover from an agent that
    hallucinates or mutates the dataset_path argument."""
    _atomic_write_json(_ACTIVE, {"dataset_path": dataset_path,
                                 "business_context": business_context,
                                 "requested_target": requested_target})


def get_active() -> dict:
    if os.path.exists(_ACTIVE):
        try:
            with open(_ACTIVE) as f:
                return json.load(f)
        except Exception:
            pass
    return {}


def resolve(dataset_path: str) -> str:
    """Return a usable dataset_path. If the agent's argument is wrong (file missing
    and no workspace for it), fall back to the pinned active run."""
    active = get_active().get("dataset_path")
    if not dataset_path:
        return active or dataset_path
    name = os.path.splitext(os.path.basename(dataset_path))[0]
    if os.path.exists(dataset_path) or os.path.exists(os.path.join(BASE, name, "state.json")):
        return dataset_path
    for suffix in ("_cleaned", "_ml_train", "_ml_test"):
        if name.endswith(suffix) and os.path.exists(os.path.join(BASE, name[:-len(suffix)], "state.json")):
            return dataset_path
    return active or dataset_path


def dataset_name(dataset_path: str) -> str:
    """Canonical run name. Agents sometimes pass the *cleaned* CSV path back in as
    `dataset_path`; map that to the original run so all artifacts share one
    workspace instead of fragmenting into `<name>_cleaned`."""
    stem = os.path.splitext(os.path.basename(dataset_path))[0]
    for suffix in ("_cleaned", "_ml_train", "_ml_test"):
        if stem.endswith(suffix):
            base = stem[: -len(suffix)]
            if os.path.exists(os.path.join(BASE, base, "state.json")):
                return base
    return stem


def run_dir(dataset_path: str) -> str:
    d = os.path.join(BASE, dataset_name(dataset_path))
    os.makedirs(os.path.join(d, "charts"), exist_ok=True)
    return d


def charts_dir(dataset_path: str) -> str:
    return os.path.join(run_dir(dataset_path), "charts")


def state_path(dataset_path: str) -> str:
    return os.path.join(run_dir(dataset_path), "state.json")


def _fresh(dataset_path: str) -> dict:
    return {"dataset_name": dataset_name(dataset_path), "dataset_path": dataset_path}


def load_state(dataset_path: str) -> dict:
    p = state_path(dataset_path)
    if not os.path.exists(p):
        return _fresh(dataset_path)
    try:
        with open(p) as f:
            return json.load(f)
    except json.JSONDecodeError:
        # Recover from a non-atomically-written / concatenated file by decoding the
        # first complete JSON object and ignoring any trailing/duplicate data.
        try:
            with open(p) as f:
                text = f.read().lstrip()
            obj, _ = json.JSONDecoder().raw_decode(text)
            if isinstance(obj, dict):
                save_state(dataset_path, obj)  # rewrite cleanly
                return obj
        except Exception:
            pass
        return _fresh(dataset_path)
    except Exception:
        return _fresh(dataset_path)


def save_state(dataset_path: str, state: dict) -> None:
    _atomic_write_json(state_path(dataset_path), state)


def update_state(dataset_path: str, **kwargs) -> dict:
    state = load_state(dataset_path)
    state.update(kwargs)
    save_state(dataset_path, state)
    return state


def load_raw(dataset_path: str) -> pd.DataFrame:
    # If the agent passed a non-existent / derived path, recover the real source.
    if not os.path.exists(dataset_path):
        state = load_state(dataset_path)
        orig = state.get("dataset_path")
        if orig and os.path.exists(orig):
            dataset_path = orig
    if dataset_path.lower().endswith((".xlsx", ".xls")):
        return pd.read_excel(dataset_path)
    return pd.read_csv(dataset_path)


def load_working(dataset_path: str) -> pd.DataFrame:
    """Return the cleaned dataframe if cleaning has run, else the raw one.
    Datetime columns are re-coerced (CSV round-trips lose dtype)."""
    state = load_state(dataset_path)
    cleaned = state.get("cleaned_path")
    df = pd.read_csv(cleaned) if (cleaned and os.path.exists(cleaned)) else load_raw(dataset_path)
    for col in state.get("profile", {}).get("datetime_columns", []):
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce")
    return df
