"""One chat client for every OpenAI-compatible endpoint.

    Ollama (on-prem)     CHIP_LLM_BASE_URL=http://localhost:11434/v1          CHIP_LLM_MODEL=gemma3:4b
    Databricks serving   CHIP_LLM_BASE_URL=https://<workspace>/serving-endpoints
                         CHIP_LLM_MODEL=<endpoint name>   CHIP_LLM_API_KEY=<access token>

The client only transports text.  What the model is allowed to say is enforced by the
validator in ``orchestrator.py``, not here.
"""
from __future__ import annotations

import json
import re

import requests


class LLMError(RuntimeError):
    """The endpoint could not be reached or did not return usable JSON."""

    def __init__(self, message: str, retryable: bool = True):
        super().__init__(message)
        self.retryable = retryable


_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.I)


def parse_json(text: str) -> dict:
    """Parse a JSON object from model output, tolerating code fences and surrounding prose."""
    cleaned = _FENCE.sub("", (text or "").strip()).strip()
    try:
        out = json.loads(cleaned)
    except ValueError:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start < 0 or end <= start:
            raise LLMError("model output is not JSON") from None
        try:
            out = json.loads(cleaned[start:end + 1])
        except ValueError as e:
            raise LLMError(f"model output is not valid JSON: {e}") from None
    if not isinstance(out, dict):
        raise LLMError("model output is JSON but not an object")
    return out


class ChatClient:
    def __init__(self, base_url: str, model: str, api_key: str = "", timeout: float = 180.0):
        self.base_url, self.model, self.timeout = base_url.rstrip("/"), model, timeout
        self.session = requests.Session()
        if api_key:
            self.session.headers["Authorization"] = f"Bearer {api_key}"

    def complete_json(self, system: str, user: str) -> dict:
        body = {"model": self.model, "temperature": 0,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                "response_format": {"type": "json_object"}}
        r = self._post(body)
        if r.status_code == 400 and "response_format" in body:      # endpoint without JSON mode
            body.pop("response_format")
            r = self._post(body)
        if r.status_code != 200:
            raise LLMError(f"LLM endpoint returned {r.status_code}: {r.text[:300]}",
                           retryable=r.status_code >= 500)
        try:
            content = r.json()["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError) as e:
            raise LLMError(f"unexpected response shape from LLM endpoint: {e}") from e
        if isinstance(content, list):                               # content parts
            content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
        return parse_json(content)

    def _post(self, body: dict) -> requests.Response:
        try:
            return self.session.post(f"{self.base_url}/chat/completions", json=body, timeout=self.timeout)
        except requests.RequestException as e:
            raise LLMError(f"LLM endpoint unreachable at {self.base_url}: {e}", retryable=False) from e

    def healthy(self) -> bool:
        try:
            return self.session.get(f"{self.base_url}/models", timeout=5).status_code == 200
        except requests.RequestException:
            return False
