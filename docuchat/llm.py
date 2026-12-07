"""LLM backends: Google Gemini, any OpenAI-compatible API (Groq, OpenAI, OpenRouter, ...) or local Ollama.

If nothing is configured, `generate` returns None and the app falls back to
showing the retrieved passages (so the demo never breaks).
"""
from __future__ import annotations

import requests

SYSTEM = (
    "Answer the question using ONLY the context. Cite sources like [1], [2]. "
    "If the answer is not in the context, say you don't know."
)


def generate(prompt: str, cfg: dict) -> str | None:
    provider = cfg.get("provider", "none")
    try:
        if provider == "openai-compatible" and cfg.get("api_key"):
            r = requests.post(
                cfg["base_url"].rstrip("/") + "/chat/completions",
                headers={"Authorization": f"Bearer {cfg['api_key']}"},
                json={
                    "model": cfg["model"],
                    "temperature": 0.1,
                    "messages": [
                        {"role": "system", "content": SYSTEM},
                        {"role": "user", "content": prompt},
                    ],
                },
                timeout=60,
            )
            r.raise_for_status()
            return r.json()["choices"][0]["message"]["content"]
        if provider == "gemini" and cfg.get("api_key"):
            model = cfg.get("model", "gemini-2.0-flash")
            r = requests.post(
                f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                headers={"x-goog-api-key": cfg["api_key"]},
                json={
                    "systemInstruction": {"parts": [{"text": SYSTEM}]},
                    "contents": [{"role": "user", "parts": [{"text": prompt}]}],
                    "generationConfig": {"temperature": 0.2},
                },
                timeout=60,
            )
            r.raise_for_status()
            return r.json()["candidates"][0]["content"]["parts"][0]["text"]
        if provider == "ollama":
            r = requests.post(
                cfg.get("base_url", "http://localhost:11434").rstrip("/") + "/api/chat",
                json={
                    "model": cfg.get("model", "mistral"),
                    "stream": False,
                    "messages": [
                        {"role": "system", "content": SYSTEM},
                        {"role": "user", "content": prompt},
                    ],
                },
                timeout=120,
            )
            r.raise_for_status()
            return r.json()["message"]["content"]
    except requests.HTTPError as e:
        body = e.response.text[:300] if e.response is not None else ""
        return f"⚠️ LLM request failed ({e.response.status_code}): {body or e}"
    except requests.RequestException as e:
        return f"⚠️ LLM request failed: {e}"
    return None
