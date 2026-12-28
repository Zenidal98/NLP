"""Creazione del modello: stesso codice per Gemini (API) e per un modello locale con Ollama."""
from __future__ import annotations

import os
import threading

from dotenv import load_dotenv
from langchain_core.callbacks import BaseCallbackHandler

load_dotenv()

# Prezzi in dollari per 1 milione di token (input, output). Fonti non ufficiali: verificare su ai.google.dev/pricing.
PRICES = {"gemini-3.5-flash-lite": (0.30, 2.50)}


class UsageCounter(BaseCallbackHandler):
    """Somma i token usati da tutte le chiamate al modello (thread-safe, perché le frasi girano in parallelo)."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.reset()

    def reset(self) -> None:
        self.input_tokens = self.output_tokens = self.calls = 0

    def on_llm_end(self, response, **kwargs) -> None:
        with self.lock:
            for gens in response.generations:
                for g in gens:
                    u = getattr(getattr(g, "message", None), "usage_metadata", None) or {}
                    self.input_tokens += u.get("input_tokens", 0)
                    self.output_tokens += u.get("output_tokens", 0)
                    self.calls += 1

    def summary(self, model: str) -> dict:
        out = {"chiamate": self.calls, "token_input": self.input_tokens, "token_output": self.output_tokens}
        if model in PRICES:
            pin, pout = PRICES[model]
            out["costo_usd"] = round(self.input_tokens / 1e6 * pin + self.output_tokens / 1e6 * pout, 4)
        return out


USAGE = UsageCounter()


def get_llm(provider: str, model: str, rps: float | None = None):
    """provider: 'gemini' (API Google) | 'ollama' (modello locale)."""
    rate_limiter = None
    if rps:
        from langchain_core.rate_limiters import InMemoryRateLimiter
        rate_limiter = InMemoryRateLimiter(requests_per_second=rps, check_every_n_seconds=0.1)

    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI
        assert os.getenv("GOOGLE_API_KEY"), "Manca GOOGLE_API_KEY nel file .env"
        # temperature=0 per risultati il più possibile riproducibili;
        # Si limita il "ragionamento" interno (più veloce ed economico): Gemini 3.x non accetta
        # thinking_budget (errore 400) e usa thinking_level="minimal"; Gemini 2.5 usa thinking_budget=0.
        thinking = {"thinking_level": "minimal"} if model.startswith("gemini-3") else {"thinking_budget": 0}
        return ChatGoogleGenerativeAI(model=model, temperature=0, **thinking,
                                      max_retries=6, timeout=120, rate_limiter=rate_limiter, callbacks=[USAGE])
    if provider == "ollama":
        from langchain_ollama import ChatOllama
        # reasoning=False spegne la modalità "thinking" (es. Qwen3); num_ctx abbastanza ampio per prompt + few-shot;
        # num_predict=4096 è un tetto ai token generati: ferma i cicli di ripetizione (una risposta normale ne usa ~500)
        return ChatOllama(model=model, temperature=0, reasoning=False, num_ctx=8192, num_predict=4096,
                          keep_alive="30m", callbacks=[USAGE])
    raise ValueError(f"provider sconosciuto: {provider}")
