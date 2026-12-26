"""The OpenAI API with structured (JSON schema) replies, and a replay of recorded replies for tests and CI."""
from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from pathlib import Path
from urllib.parse import urlparse

import httpx

log = logging.getLogger(__name__)


class ModelError(RuntimeError):
    pass


def key_for(name: str, user: str) -> str:
    """Recordings are matched on the task and its input, so rewording the instructions does not orphan them."""
    return hashlib.sha256(f"{name}\n{user}".encode()).hexdigest()[:20]


class OpenAIModel:
    def __init__(self, model: str, record_to: Path | None = None, client: httpx.Client | None = None):
        self.model = model
        self.record_to = record_to
        self.key = os.environ.get("OPENAI_API_KEY", "")
        self.base = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        address = urlparse(self.base)
        if address.scheme != "https" and address.hostname not in ("localhost", "127.0.0.1", "::1"):
            raise ModelError("OPENAI_BASE_URL must use https, so the key is never sent in the clear")
        if not self.key:
            raise ModelError("OPENAI_API_KEY is not set (copy .env.example to .env)")
        self.client = client or httpx.Client(timeout=120)

    def ask_json(self, name: str, system: str, user: str, schema: dict) -> dict:
        """One request whose reply must match `schema`. `name` labels the task."""
        body = {"model": self.model,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                "response_format": {"type": "json_schema", "json_schema": {"name": name, "strict": True, "schema": schema}}}
        for attempt in range(4):
            try:
                r = self.client.post(f"{self.base}/chat/completions", headers={"Authorization": f"Bearer {self.key}"}, json=body)
            except httpx.HTTPError as exc:
                if attempt == 3:
                    raise ModelError(f"Could not reach the model: {type(exc).__name__}") from exc
            else:
                if r.status_code == 200:
                    break
                if r.status_code not in (429, 500, 502, 503) or attempt == 3:
                    # the provider's message can quote parts of the key, so it is neither shown nor logged
                    log.warning("model API answered %s", r.status_code)
                    raise ModelError(f"The model service refused the request (status {r.status_code}). Check the API key and model name.")
            time.sleep(2 ** attempt)
        try:
            data = json.loads(r.json()["choices"][0]["message"]["content"])
            if not isinstance(data, dict):
                raise TypeError
        except (ValueError, LookupError, TypeError) as exc:
            raise ModelError("The model service sent a reply that could not be read.") from exc
        if self.record_to:
            saved = json.loads(self.record_to.read_text()) if self.record_to.exists() else {}
            saved[key_for(name, user)] = data
            self.record_to.write_text(json.dumps(saved, indent=1, sort_keys=True))
        return data


class ReplayModel:
    def __init__(self, path: Path, model: str = "replay"):
        self.model = model
        self.saved = json.loads(Path(path).read_text())

    def ask_json(self, name: str, system: str, user: str, schema: dict) -> dict:
        found = self.saved.get(key_for(name, user))
        if found is None:
            raise ModelError("No recorded reply for this request: run the live evaluation to record it")
        return found
