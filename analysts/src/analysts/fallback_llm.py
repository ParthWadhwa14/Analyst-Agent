"""
A CrewAI LLM with an automatic Groq model-fallback ladder.

CrewAI's stock LLM dies on a single model's rate limit. Groq enforces *per-model*
tokens-per-minute buckets, so when one model is throttled we switch to the next
model (a fresh bucket) and keep going. If the whole ladder is exhausted we pause
briefly for the buckets to refill and reset to the top — so a long multi-agent
run survives free-tier limits.

Implemented as a factory that wraps the instance's `call` method (CrewAI's LLM is
a permissive pydantic model, so this is safe and avoids its provider-routing
`__new__`).
"""

from __future__ import annotations

import time
from crewai import LLM

# Strong + higher-TPM models first, lighter ones as fallback.
CREW_LADDER = [
    "groq/llama-3.3-70b-versatile",                  # strong, 12K TPM
    "groq/openai/gpt-oss-120b",                       # strongest reasoning, 8K TPM
    "groq/qwen/qwen3-32b",
    "groq/meta-llama/llama-4-scout-17b-16e-instruct",
    "groq/openai/gpt-oss-20b",
    "groq/llama-3.1-8b-instant",                       # fast last resort
]

_RATE_HINTS = ("rate", "429", "quota", "tokens per minute", "tpm", "ratelimit", "rate_limit",
               # a different model often formats a tool call correctly when one fails:
               "tool_use_failed", "did not match schema", "tool call validation")


def make_fallback_llm(api_key: str, models=None, temperature: float = 0.3) -> LLM:
    models = models or CREW_LADDER
    llm = LLM(model=models[0], api_key=api_key, temperature=temperature)
    original_call = llm.call
    state = {"mi": 0, "cycles": 0}

    def call(*args, **kwargs):
        last_err = None
        while state["mi"] < len(models):
            llm.model = models[state["mi"]]
            try:
                return original_call(*args, **kwargs)
            except Exception as e:
                if any(h in str(e).lower() for h in _RATE_HINTS):
                    print(f"[crew-llm] '{llm.model}' rate limited → switching to next model.")
                    state["mi"] += 1
                    last_err = e
                    continue
                raise
        if state["cycles"] < 2:
            state["cycles"] += 1
            print("[crew-llm] full ladder throttled; cooling down 25s then retrying from top.")
            time.sleep(25)
            state["mi"] = 0
            return call(*args, **kwargs)
        raise last_err

    llm.call = call
    return llm


# Backwards-compatible name.
def FallbackLLM(api_key: str, models=None, temperature: float = 0.3) -> LLM:
    return make_fallback_llm(api_key, models, temperature)
