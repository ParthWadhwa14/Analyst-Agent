"""
Groq LLM wrapper with an automatic multi-model fallback ladder.

The key behaviour the user asked for: "use the groq api key with many models on
fallback and if the limit of one finishes then the other should start from the
very next step, also use the best models first."

Implementation:
  - A ranked ladder of Groq models (strongest reasoning first, fastest last).
  - Each call starts at the *current* working model. If that model is rate
    limited / out of quota, we permanently advance past it so every subsequent
    call resumes on the next model "from the very next step".
  - Transient errors are retried a couple of times with backoff before we give
    up on a model.
  - If every model is exhausted, complete() returns None so the caller can fall
    back to a deterministic template (the pipeline never crashes).
"""

from __future__ import annotations

import os
import time
from typing import Optional

try:
    from groq import Groq
    from groq import RateLimitError, APIStatusError, APIConnectionError
except Exception:  # pragma: no cover - groq must be installed
    Groq = None
    RateLimitError = APIStatusError = APIConnectionError = Exception


# Best -> fallback. Verified available on the account's Groq endpoint.
MODEL_LADDER = [
    "openai/gpt-oss-120b",                       # strongest reasoning
    "llama-3.3-70b-versatile",                   # strong general model
    "qwen/qwen3-32b",                            # solid mid-tier
    "meta-llama/llama-4-scout-17b-16e-instruct", # fast, capable
    "openai/gpt-oss-20b",                         # light fallback
    "llama-3.1-8b-instant",                       # fastest last resort
]


class GroqLLM:
    """Thin chat wrapper with sticky model fallback."""

    def __init__(self, api_key: Optional[str] = None, models: Optional[list] = None,
                 max_retries: int = 2, retry_delay: float = 4.0):
        self.api_key = api_key or os.getenv("GROQ_API_KEY")
        self.models = models or MODEL_LADDER
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self._idx = 0  # current model pointer; only moves forward
        self.client = Groq(api_key=self.api_key) if (Groq and self.api_key) else None

    @property
    def available(self) -> bool:
        return self.client is not None and self._idx < len(self.models)

    def current_model(self) -> Optional[str]:
        return self.models[self._idx] if self._idx < len(self.models) else None

    def complete(self, prompt: str, system: str = "You are a helpful expert assistant.",
                 max_tokens: int = 1600, temperature: float = 0.4) -> Optional[str]:
        """Return the model's text, or None if every model is exhausted."""
        if self.client is None:
            return None

        while self._idx < len(self.models):
            model = self.models[self._idx]
            for attempt in range(self.max_retries):
                try:
                    resp = self.client.chat.completions.create(
                        model=model,
                        messages=[
                            {"role": "system", "content": system},
                            {"role": "user", "content": prompt},
                        ],
                        max_tokens=max_tokens,
                        temperature=temperature,
                    )
                    return (resp.choices[0].message.content or "").strip()
                except RateLimitError:
                    # Quota for this model is spent -> permanently move to the next.
                    print(f"[llm] rate limited on {model}; advancing to next model.")
                    break
                except (APIConnectionError, APIStatusError) as e:
                    print(f"[llm] transient error on {model} ({e}); retry {attempt+1}/{self.max_retries}")
                    time.sleep(self.retry_delay)
                    continue
                except Exception as e:  # unexpected -> advance model, don't crash pipeline
                    print(f"[llm] error on {model}: {e}; advancing to next model.")
                    break
            # exhausted retries or rate limited -> advance pointer permanently
            self._idx += 1

        print("[llm] all models exhausted; falling back to deterministic template.")
        return None
