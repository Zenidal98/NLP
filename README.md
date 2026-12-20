"""Creazione del modello: stesso codice per Gemini (API) e per un modello locale con Ollama."""
from __future__ import annotations

import os

from dotenv import load_dotenv

load_dotenv()


def get_llm(provider: str, model: str, rps: float | None = None):
    """provider: 'gemini' | 'ollama' | 'fake' (solo per i test, nessuna chiamata esterna)."""
    rate_limiter = None
    if rps:
        from langchain_core.rate_limiters import InMemoryRateLimiter
        rate_limiter = InMemoryRateLimiter(requests_per_second=rps, check_every_n_seconds=0.1)

    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI
        assert os.getenv("GOOGLE_API_KEY"), "Manca GOOGLE_API_KEY nel file .env"
        # temperature=0 per risultati il più possibile riproducibili;
        # thinking_budget=0 disattiva il "ragionamento" interno nei modelli Flash che lo supportano
        # (più veloce ed economico). Puoi provare a rimuoverlo come esperimento.
        return ChatGoogleGenerativeAI(model=model, temperature=0, thinking_budget=0,
                                      max_retries=6, timeout=120, rate_limiter=rate_limiter)
    if provider == "ollama":
        from langchain_ollama import ChatOllama
        # reasoning=False spegne la modalità "thinking" (es. Qwen3); num_ctx abbastanza ampio per prompt + few-shot
        return ChatOllama(model=model, temperature=0, reasoning=False, num_ctx=8192, keep_alive="30m")
    if provider == "fake":
        from fake_llm import FakeLLM
        return FakeLLM()
    raise ValueError(f"provider sconosciuto: {provider}")
