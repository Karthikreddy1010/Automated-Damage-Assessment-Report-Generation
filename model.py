"""
model.py — LLM interaction with locally running Ollama (Qwen3-4B)

This module handles all communication with the Ollama API endpoint.
No cloud APIs are used; everything runs on the local machine.
"""

import requests
import json
from typing import Optional

# Default Ollama API endpoint (local)
OLLAMA_BASE_URL = "http://localhost:11434"
DEFAULT_MODEL = "qwen2.5:3b"  # Qwen2.5-3B via Ollama — matches project proposal

# ---------------------------------------------------------------------------
# Qwen model catalogue
# Pull any of these with:  ollama pull <model_tag>
# ---------------------------------------------------------------------------
QWEN_MODELS = {
    # ── Qwen 2.5 series (older, very stable) ─────────────────────────────
    "qwen2.5:3b":  {
        "ram_gb": 2.5,
        "notes": "Baseline — fastest, lowest RAM. Good structured output.",
    },
    "qwen2.5:7b":  {
        "ram_gb": 5,
        "notes": "Better reasoning than 3B; still fits on most laptops.",
    },
    "qwen2.5:14b": {
        "ram_gb": 9,
        "notes": "Near GPT-3.5 quality; requires 16 GB RAM.",
    },
    # ── Qwen 3 series (newer, better instruction following) ───────────────
    "qwen3:4b":    {
        "ram_gb": 3,
        "notes": "Recommended upgrade from 2.5:3b — better format adherence.",
    },
    "qwen3:8b":    {
        "ram_gb": 6,
        "notes": "Best quality/speed balance for 8–16 GB RAM machines.",
    },
    "qwen3:14b":   {
        "ram_gb": 10,
        "notes": "High quality; needs 16+ GB RAM.",
    },
    "qwen3:32b":   {
        "ram_gb": 22,
        "notes": "Near frontier quality; workstation / large-RAM only.",
    },
}


def check_ollama_running() -> bool:
    """Check whether the Ollama server is up and reachable."""
    try:
        response = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=5)
        return response.status_code == 200
    except requests.exceptions.ConnectionError:
        return False


def list_qwen_models() -> None:
    """Print the Qwen model catalogue with RAM requirements and pull commands."""
    pulled = list_available_models()
    print(f"\n{'─'*65}")
    print(f"  {'Model':<18} {'RAM':>6}  {'Pulled':>6}  Notes")
    print(f"{'─'*65}")
    for tag, info in QWEN_MODELS.items():
        status = "✓" if tag in pulled else "–"
        print(
            f"  {tag:<18} {info['ram_gb']:>4.1f}GB  {status:>6}  {info['notes']}"
        )
    print(f"{'─'*65}")
    print("  Pull a model:  ollama pull <model_tag>\n")


def list_available_models() -> list[str]:
    """Return a list of model names currently pulled in Ollama."""
    try:
        response = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=5)
        if response.status_code == 200:
            data = response.json()
            return [m["name"] for m in data.get("models", [])]
    except Exception:
        pass
    return []


def generate_report(
    system_prompt: str,
    user_prompt: str,
    model: str = DEFAULT_MODEL,
    temperature: float = 0.3,
    max_tokens: int = 600,
) -> str:
    """
    Send a chat completion request to the local Ollama server.

    Args:
        system_prompt: Instructions that define the LLM's role and output format.
        user_prompt:   The actual damage input for this specific report.
        model:         Ollama model tag to use.
        temperature:   Lower = more deterministic / structured output.
        max_tokens:    Maximum tokens the model may generate.

    Returns:
        The raw text response from the model.
    """
    if not check_ollama_running():
        raise ConnectionError(
            "Ollama is not running. Start it with: ollama serve"
        )

    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "options": {
            "temperature": temperature,
            "num_predict": max_tokens,
        },
        "stream": False,  # Return complete response at once
    }

    try:
        response = requests.post(
            f"{OLLAMA_BASE_URL}/api/chat",
            json=payload,
            timeout=180,  # Allow up to 2 min for slower CPUs
        )
        response.raise_for_status()
        data = response.json()
        return data["message"]["content"].strip()

    except requests.exceptions.Timeout:
        raise TimeoutError(
            "Model took too long to respond. Try a shorter input or a smaller model."
        )
    except requests.exceptions.HTTPError as e:
        raise RuntimeError(f"Ollama API error: {e}")
    except KeyError:
        raise RuntimeError("Unexpected response format from Ollama.")