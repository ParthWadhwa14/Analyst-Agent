"""
CrewAI patches `warnings.warn` with a shim that rejects the `skip_file_prefixes`
keyword (Python 3.12+). matplotlib/seaborn pass that keyword, which crashes chart
rendering *inside a tool call*. This context manager temporarily wraps whatever
`warnings.warn` is currently active so the offending kwarg is stripped.
"""

from __future__ import annotations

import warnings
import contextlib


@contextlib.contextmanager
def tolerant_warnings():
    current = warnings.warn

    def safe(*args, **kwargs):
        # Warnings are non-essential — they must never crash chart rendering.
        kwargs.pop("skip_file_prefixes", None)
        try:
            return current(*args, **kwargs)
        except Exception:
            try:
                return current(args[0], args[1]) if len(args) > 1 else current(args[0] if args else "")
            except Exception:
                return None

    warnings.warn = safe
    try:
        yield
    finally:
        warnings.warn = current
