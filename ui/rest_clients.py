"""Direct REST calls to DeepSeek and Gemini for the test UI's prompt lab (no ROS).

These bypass the ROS nodes so system prompts can be iterated quickly: the request is built
here, sent with ``httpx.AsyncClient`` (NiceGUI awaits the handler without blocking its
timers) and the model's text comes back for display. Keys are passed in; never logged.
"""
from __future__ import annotations

import base64

DEEPSEEK_URL = "https://api.deepseek.com/chat/completions"
GEMINI_URL = "https://generativelanguage.googleapis.com/{version}/models/{model}:generateContent"


def deepseek_request(key: str, system: str, prompt: str, model: str = "deepseek-chat",
                     temperature: float = 0.0, json_mode: bool = True) -> tuple[str, dict, dict]:
    """(url, headers, body) for DeepSeek's OpenAI-compatible chat API. JSON mode needs the
    word "json" somewhere in the prompt; it is added to the system prompt if missing."""
    if json_mode and "json" not in (system + prompt).lower():
        system = (system + "\nAnswer in json.").strip()
    body = {"model": model, "temperature": temperature, "stream": False, "max_tokens": 1024,
            "messages": ([{"role": "system", "content": system}] if system else [])
            + [{"role": "user", "content": prompt}]}
    if json_mode:
        body["response_format"] = {"type": "json_object"}
    return DEEPSEEK_URL, {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}, body


def deepseek_text(data: dict) -> str:
    try:
        return data["choices"][0]["message"]["content"] or ""
    except (KeyError, IndexError, TypeError):
        raise RuntimeError(f"unexpected DeepSeek answer: {str(data)[:300]}") from None


def gemini_request(key: str, model: str, prompt: str, system: str = "", jpeg: bytes | str | None = None,
                   temperature: float = 0.5, json_mode: bool = True, thinking_budget: int = -1,
                   version: str = "v1beta") -> tuple[str, dict, dict]:
    """(url, headers, body) for Gemini's generateContent REST API. ``jpeg``: bytes, or a
    base64 string (e.g. the UI's latest camera frame), sent inline before the prompt."""
    parts = []
    if jpeg:
        b64 = jpeg if isinstance(jpeg, str) else base64.b64encode(jpeg).decode()
        parts.append({"inline_data": {"mime_type": "image/jpeg", "data": b64}})
    parts.append({"text": prompt})
    cfg = {"temperature": temperature}
    if json_mode:
        cfg["responseMimeType"] = "application/json"
    if thinking_budget >= 0:
        cfg["thinkingConfig"] = {"thinkingBudget": thinking_budget}
    body = {"contents": [{"role": "user", "parts": parts}], "generationConfig": cfg}
    if system:
        body["systemInstruction"] = {"parts": [{"text": system}]}
    return (GEMINI_URL.format(version=version, model=model),
            {"x-goog-api-key": key, "Content-Type": "application/json"}, body)


def gemini_text(data: dict) -> str:
    """The answer's text (thought summaries left out)."""
    try:
        parts = data["candidates"][0]["content"]["parts"]
    except (KeyError, IndexError, TypeError):
        reason = (data.get("promptFeedback") or {}).get("blockReason") if isinstance(data, dict) else None
        raise RuntimeError(f"no answer from Gemini{f' (blocked: {reason})' if reason else ''}: "
                           f"{str(data)[:300]}") from None
    return "".join(p.get("text", "") for p in parts if not p.get("thought"))


def _error(resp) -> RuntimeError:
    try:
        msg = resp.json().get("error", {})
        msg = msg.get("message", msg) if isinstance(msg, dict) else msg
    except ValueError:
        msg = resp.text[:300]
    return RuntimeError(f"HTTP {resp.status_code}: {str(msg)[:300]}")


async def call_deepseek(client, key: str, system: str, prompt: str, **kw) -> str:
    url, headers, body = deepseek_request(key, system, prompt, **kw)
    resp = await client.post(url, headers=headers, json=body)
    if resp.status_code != 200:
        raise _error(resp)
    return deepseek_text(resp.json())


async def call_gemini(client, key: str, model: str, prompt: str, **kw) -> str:
    url, headers, body = gemini_request(key, model, prompt, **kw)
    resp = await client.post(url, headers=headers, json=body)
    if resp.status_code != 200:
        raise _error(resp)
    return gemini_text(resp.json())
