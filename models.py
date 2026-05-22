"""
LLM factory — returns a LangChain-compatible chat model.

Supported backends:
  gpt-4o          OpenAI GPT-4o          (OPENAI_API_KEY)
  gpt-3.5-turbo   OpenAI GPT-3.5 Turbo   (OPENAI_API_KEY)
  llama4          Meta LLaMA 4 Scout     (LLAMA_API_KEY)
  deepseek-r1     DeepSeek R1            (DEEPSEEK_API_KEY)
"""

import os
from langchain_openai import ChatOpenAI


def get_llm(name: str, temperature: float = 0.0, max_tokens: int = 1024):
    """Return a LangChain BaseChatModel for the requested backend."""
    name = name.lower()

    # ── OpenAI ────────────────────────────────────────────────────────────
    if name in ("gpt-4o", "gpt-3.5-turbo"):
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise EnvironmentError("OPENAI_API_KEY not set.")
        return ChatOpenAI(
            model=name,
            temperature=temperature,
            max_tokens=max_tokens,
            api_key=api_key,
        )

    # ── LLaMA 4 (OpenAI-compatible endpoint) ─────────────────────────────
    if name == "llama4":
        api_key  = os.getenv("LLAMA_API_KEY") or os.getenv("OPENAI_API_KEY")
        base_url = os.getenv("LLAMA_API_BASE", "https://api.llama.com/v1")
        if not api_key:
            raise EnvironmentError("LLAMA_API_KEY not set.")
        return ChatOpenAI(
            model="meta-llama/llama-4-scout-17b-16e-instruct",
            temperature=temperature,
            max_tokens=max_tokens,
            api_key=api_key,
            base_url=base_url,
        )

    # ── DeepSeek R1 (OpenAI-compatible endpoint) ──────────────────────────
    if name == "deepseek-r1":
        api_key = os.getenv("DEEPSEEK_API_KEY")
        if not api_key:
            raise EnvironmentError("DEEPSEEK_API_KEY not set.")
        return ChatOpenAI(
            model="deepseek-reasoner",
            temperature=temperature,
            max_tokens=max_tokens,
            api_key=api_key,
            base_url="https://api.deepseek.com/v1",
        )

    raise ValueError(
        f"Unknown model '{name}'. "
        "Choose from: gpt-4o, gpt-3.5-turbo, llama4, deepseek-r1"
    )
