"""Prompt-lab REST requests (no network: the HTTP client is faked)."""
import asyncio
import base64
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import rest_clients as rc  # noqa: E402


def test_deepseek_request_json_mode():
    url, headers, body = rc.deepseek_request("k", "You drive robots.", "go forward")
    assert url == "https://api.deepseek.com/chat/completions" and headers["Authorization"] == "Bearer k"
    assert body["response_format"] == {"type": "json_object"}
    assert "json" in body["messages"][0]["content"].lower()     # JSON mode needs the word
    assert body["messages"][1] == {"role": "user", "content": "go forward"}
    _, _, body = rc.deepseek_request("k", "", "hi", json_mode=False)
    assert "response_format" not in body and body["messages"] == [{"role": "user", "content": "hi"}]


def test_gemini_request_with_image_and_options():
    url, headers, body = rc.gemini_request("k", "gemini-3.8-flash", "point", system="be brief", jpeg=b"\xff\xd8x",
                                           thinking_budget=0)
    assert url.endswith("/v1beta/models/gemini-3.8-flash:generateContent") and headers["x-goog-api-key"] == "k"
    parts = body["contents"][0]["parts"]
    assert parts[0]["inline_data"] == {"mime_type": "image/jpeg", "data": base64.b64encode(b"\xff\xd8x").decode()}
    assert parts[1] == {"text": "point"}
    assert body["generationConfig"]["responseMimeType"] == "application/json"
    assert body["generationConfig"]["thinkingConfig"] == {"thinkingBudget": 0}
    assert body["systemInstruction"]["parts"][0]["text"] == "be brief"
    _, _, body = rc.gemini_request("k", "m", "p", jpeg="QUJD")   # already base64
    assert body["contents"][0]["parts"][0]["inline_data"]["data"] == "QUJD"


def test_answer_text_and_errors():
    assert rc.gemini_text({"candidates": [{"content": {"parts": [{"text": "thinking", "thought": True},
                                                                  {"text": "[1]"}]}}]}) == "[1]"
    with pytest.raises(RuntimeError, match="blocked: SAFETY"):
        rc.gemini_text({"promptFeedback": {"blockReason": "SAFETY"}})
    assert rc.deepseek_text({"choices": [{"message": {"content": "{}"}}]}) == "{}"


def test_async_calls_report_http_errors():
    class Resp:
        def __init__(self, code, data):
            self.status_code, self._data, self.text = code, data, str(data)

        def json(self):
            return self._data

    class Client:
        def __init__(self, resp):
            self.resp, self.sent = resp, None

        async def post(self, url, headers, json):
            self.sent = (url, json)
            return self.resp

    ok = Client(Resp(200, {"choices": [{"message": {"content": '{"reply": "ok"}'}}]}))
    assert asyncio.run(rc.call_deepseek(ok, "k", "sys", "go")) == '{"reply": "ok"}'
    bad = Client(Resp(400, {"error": {"message": "API key not valid"}}))
    with pytest.raises(RuntimeError, match="HTTP 400: API key not valid"):
        asyncio.run(rc.call_gemini(bad, "k", "m", "p"))
