"""Future Hermes Agent backend. MVP talks to the 27B llama-server directly.

When Hermes gateway API server is running (localhost:8642), `--backend hermes`
forwards the committed utterance as a user chat turn so the 27B can drive
agentic tools. Point Hermes `model.base_url` at this project's llama-server
(`http://127.0.0.1:8080/v1`) so the local 27B is the agent core.
"""

from __future__ import annotations

import json
from http.client import HTTPException
from typing import Iterator
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request

from .config import BrainConfig, is_loopback
from .llm import LlamaBrain, apply_llama_timings
from .server import LlamaServerError


class HermesBrain(LlamaBrain):
    """OpenAI-compatible client aimed at Hermes Agent's API server, not llama-server."""

    def __init__(self, cfg: BrainConfig):
        super().__init__(cfg)
        self.base_url = (cfg.hermes_api or "http://127.0.0.1:8642").rstrip("/")

    def _stream(self, messages: list[dict], gen: int = 0, stats=None, max_tokens: int | None = None) -> Iterator[str]:
        payload = {
            "messages": messages,
            "temperature": self.cfg.temperature,
            "max_tokens": int(max_tokens or self.cfg.max_tokens),
            "stream": True,
        }
        data = json.dumps(payload).encode("utf-8")
        headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
        req = Request(
            self.base_url + "/v1/chat/completions",
            data=data,
            headers=headers,
            method="POST",
        )
        key = self.cfg.hermes_api_key
        if key and (self.cfg.allow_lan or is_loopback(urlsplit(self.base_url).hostname)):
            # Unredirected: the key must not follow a redirect to another host.
            req.add_unredirected_header("Authorization", f"Bearer {key}")
        try:
            for evt in self._sse(req, gen):
                if stats is not None:
                    apply_llama_timings(stats, evt)
                choices = evt.get("choices") or []
                if not choices:
                    continue
                delta = (choices[0].get("delta") or {}).get("content") or ""
                if delta:
                    yield delta
        except HTTPError as e:
            if gen != self._gen:
                return
            body = e.read().decode("utf-8", errors="replace")
            hint = "Leave --backend llm for the local 27B, or start Hermes gateway."
            if key and not req.has_header("Authorization"):
                hint = "The API key is only sent to a loopback address unless --allow-lan is given."
            raise LlamaServerError(f"Hermes API {self.base_url} HTTP {e.code}: {body[:800]}. {hint}") from e
        except URLError as e:
            if gen != self._gen:
                return
            raise LlamaServerError(
                f"Hermes API not reachable at {self.base_url}: {e.reason}. "
                "MVP uses --backend llm (local Qwen3.8-27B)."
            ) from e
        except (OSError, ValueError, HTTPException) as e:
            if gen != self._gen:
                return
            raise LlamaServerError(f"Hermes stream dropped: {e!r}") from e


def make_brain(cfg: BrainConfig) -> LlamaBrain:
    if (cfg.backend or "llm").strip().lower() == "hermes":
        return HermesBrain(cfg)
    return LlamaBrain(cfg)
