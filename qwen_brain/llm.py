"""Streaming chat client for local llama-server (OpenAI-compatible)."""

from __future__ import annotations

import json
import re
import socket
import threading
import time
from dataclasses import dataclass
from http.client import HTTPException
from typing import Callable, Iterator, Optional
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .config import BrainConfig, VOICE_SYSTEM_PROMPT
from .metrics import tok_per_sec
from .server import LlamaServerError

# How many turns to drop at once when history is over the cap (see _trim).
HISTORY_TRIM_TURNS = 2

THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
THINK_OPEN = "<think>"
THINK_CLOSE = "</think>"
_DETAIL_RE = re.compile(
    r"\b("
    r"detail|detailed|jelasin|jelaskan|explain|elaborate|panjang|lengkap|"
    r"rinci|kenapa|why|how does|bagaimana cara|step by step|break it down|"
    r"tell me (everything|more)|kasih tau semua"
    r")\b",
    re.I,
)


def reply_token_budget(text: str, cfg: BrainConfig) -> int:
    """Short chat stays snappy; detailed or long prompts get a real answer."""
    short = max(24, int(cfg.max_tokens or 48))
    long = max(short, int(cfg.max_tokens_long or 384))
    t = (text or "").strip()
    if not t:
        return short
    words = len(re.findall(r"\S+", t))
    if words <= 2:
        return min(short, 24)
    if _DETAIL_RE.search(t) or words >= 40 or len(t) >= 220:
        return long
    if words >= 22 or len(t) >= 120:
        return min(long, max(short * 2, 128))
    return short


@dataclass
class ChatTurn:
    role: str
    content: str


@dataclass
class StreamStats:
    first_token_ms: float = 0.0
    total_ms: float = 0.0
    decode_ms: float = 0.0
    tokens: int = 0
    chunks: int = 0
    chars: int = 0
    prompt_tokens: int = 0
    prompt_ms: float = 0.0
    predicted_ms: float = 0.0
    tok_s: float = 0.0
    cancelled: bool = False


class LlamaBrain:
    def __init__(self, cfg: BrainConfig):
        self.cfg = cfg
        self.base_url = cfg.url.rstrip("/")
        self.history: list[ChatTurn] = []
        self._gen = 0
        # Every open stream. warm() and a real turn can overlap.
        self._live: set = set()
        self._resp_lock = threading.Lock()
        self._history_lock = threading.Lock()

    def cancel(self) -> None:
        """Abort the in-flight HTTP stream so the GPU slot is freed immediately."""
        self._gen += 1
        with self._resp_lock:
            for resp in self._live:
                _abort_socket(resp)

    def ticket(self) -> int:
        """Pass to ask(gen=...) so a cancel() made before ask() starts still counts."""
        return self._gen

    def ready(self) -> bool:
        from .server import health

        return health(self.base_url)

    def ask(
        self,
        user_text: str,
        on_token: Optional[Callable[[str, StreamStats], None]] = None,
        *,
        remember: bool = True,
        gen: Optional[int] = None,
    ) -> tuple[str, StreamStats]:
        if gen is None:
            self._gen += 1
            gen = self._gen
        prompt = user_text.strip()
        stats = StreamStats()
        t0 = time.perf_counter()
        t_first: float | None = None
        pieces: list[str] = []
        first = True
        budget = reply_token_budget(prompt, self.cfg)
        try:
            messages = self._messages(prompt)
            for delta in self._stream(messages, gen, stats, max_tokens=budget):
                if gen != self._gen:
                    break
                if not delta:
                    continue
                now = time.perf_counter()
                if first:
                    stats.first_token_ms = (now - t0) * 1000.0
                    t_first = now
                    first = False
                pieces.append(delta)
                stats.chunks += 1
                stats.chars += len(delta)
                if stats.tokens < stats.chunks:
                    stats.tokens = stats.chunks
                if t_first is not None:
                    decode_s = now - t_first
                    if decode_s > 0.05:
                        stats.decode_ms = decode_s * 1000.0
                        if stats.tok_s <= 0 or not stats.predicted_ms:
                            stats.tok_s = stats.tokens / decode_s
                if on_token is not None:
                    on_token(delta, stats)
        except Exception:
            if gen != self._gen:
                stats.cancelled = True
                stats.total_ms = (time.perf_counter() - t0) * 1000.0
                return "", stats
            # A cut-off reply is an error, never a finished turn.
            raise
        text = strip_think("".join(pieces)).strip()
        stats.total_ms = (time.perf_counter() - t0) * 1000.0
        if stats.decode_ms <= 0 and stats.first_token_ms > 0:
            stats.decode_ms = max(0.0, stats.total_ms - stats.first_token_ms)
        if stats.tok_s <= 0:
            stats.tok_s = tok_per_sec(stats.tokens, stats.decode_ms or stats.total_ms)
        cancelled = gen != self._gen
        stats.cancelled = cancelled
        if remember and not cancelled:
            self.remember_turn(prompt, text)
        return text, stats

    def load_turns(self, turns: list[tuple[str, str]]) -> None:
        """Put the newest saved turns that fit back into the context."""
        # About 3 characters per token, less the system prompt and one long reply.
        room = max(0, self.cfg.ctx - self.cfg.max_tokens_long - 600) * 3
        kept: list[ChatTurn] = []
        for user, assistant in reversed(turns[-self.cfg.history_turns :]):
            room -= len(user) + len(assistant)
            if room < 0:
                break
            kept[:0] = [ChatTurn("user", user), ChatTurn("assistant", assistant)]
        with self._history_lock:
            self.history = kept

    def remember_turn(self, user_text: str, assistant_text: str) -> None:
        """Commit a previously speculative result to conversation history."""
        user = (user_text or "").strip()
        assistant = (assistant_text or "").strip()
        if not user or not assistant:
            return
        with self._history_lock:
            self.history.extend((ChatTurn("user", user), ChatTurn("assistant", assistant)))
            self._trim()

    def _trim(self) -> None:
        # Drop history in blocks, not one turn at a time. Dropping the oldest
        # turn every turn shifts every later message, so llama-server's
        # prefix cache misses and re-prefills the whole history on each ask
        # (~+600 ms TTFT at 5 turns). Dropping HISTORY_TRIM_TURNS at once
        # keeps the prefix stable for that many turns in between.
        cap = max(2, int(self.cfg.history_turns) * 2)
        if len(self.history) <= cap:
            return
        floor = max(2, cap - HISTORY_TRIM_TURNS * 2)
        keep = self.history[-floor:]
        while keep and keep[0].role != "user":
            keep = keep[1:]
        self.history = keep

    def warm(self) -> None:
        """Prefill the system prompt once so the first turn is not a cold start.

        Must not call cancel(): a real ask() that starts meanwhile bumps _gen
        and this loop simply stops; _sse closes its own response.
        """
        gen = self._gen
        try:
            for _ in self._stream(self._messages("hai"), gen, None, max_tokens=1):
                break
        except Exception:
            pass

    def _messages(self, pending_user: str = "") -> list[dict]:
        msgs = [{"role": "system", "content": self.cfg.system_prompt or VOICE_SYSTEM_PROMPT}]
        turns: list[ChatTurn] = list(self.history)
        if pending_user:
            turns.append(ChatTurn("user", pending_user))
        # No per-turn steer on the last user message: it changed every turn,
        # which invalidated the KV prefix from that point and re-prefilled
        # the previous exchange on every request. The system prompt carries
        # the same rules and stays cached.
        for turn in turns:
            msgs.append({"role": turn.role, "content": turn.content})
        return msgs

    def _stream(
        self,
        messages: list[dict],
        gen: int = 0,
        stats: StreamStats | None = None,
        max_tokens: int | None = None,
    ) -> Iterator[str]:
        payload = {
            "messages": messages,
            "temperature": self.cfg.temperature,
            "top_p": self.cfg.top_p,
            "top_k": self.cfg.top_k,
            "min_p": 0.0,
            "repeat_penalty": 1.12,
            "max_tokens": int(max_tokens or self.cfg.max_tokens),
            "stream": True,
            "stream_options": {"include_usage": True},
            "cache_prompt": True,
            "chat_template_kwargs": {"enable_thinking": False},
            "reasoning_budget": 0,
        }
        data = json.dumps(payload).encode("utf-8")
        req = Request(
            self.base_url + "/v1/chat/completions",
            data=data,
            headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
            method="POST",
        )
        hold = ""
        try:
            for evt in self._sse(req, gen):
                if stats is not None:
                    apply_llama_timings(stats, evt)
                choices = evt.get("choices") or []
                if not choices:
                    continue
                delta = (choices[0].get("delta") or {}).get("content") or ""
                if not delta:
                    continue
                hold += delta
                hold, emit = split_think_stream(hold)
                if emit:
                    yield emit
            # An unclosed think block is dropped; a lone "<" is real text.
            if hold and gen == self._gen and not hold.startswith(THINK_OPEN):
                yield hold
        except HTTPError as e:
            if gen != self._gen:
                return
            body = e.read().decode("utf-8", errors="replace")
            raise LlamaServerError(f"/v1/chat/completions HTTP {e.code}: {body[:800]}") from e
        except URLError as e:
            if gen != self._gen:
                return
            raise LlamaServerError(f"Cannot reach brain llama-server at {self.base_url}: {e.reason}") from e
        except (OSError, ValueError, HTTPException) as e:
            if gen != self._gen:
                return
            raise LlamaServerError(f"brain stream dropped: {e!r}") from e

    def _sse(self, req: Request, gen: int) -> Iterator[dict]:
        if gen != self._gen:
            return
        resp = urlopen(req, timeout=120.0)
        with self._resp_lock:
            self._live.add(resp)
        try:
            yield from iter_sse(resp, lambda: gen == self._gen)
        finally:
            with self._resp_lock:
                self._live.discard(resp)
            resp.close()


def _abort_socket(resp) -> None:
    """Wake a thread blocked in a read of `resp`.

    resp.close() would wait for that read to finish, and shutdown() alone
    does not wake it on Windows, so the handle is closed as well.
    """
    sock = getattr(getattr(resp.fp, "raw", None), "_sock", None)
    if sock is None:
        return
    try:
        sock.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass
    try:
        fd = sock.detach()
        if fd >= 0:
            socket.close(fd)
    except OSError:
        pass


def iter_sse(resp, live: Callable[[], bool]) -> Iterator[dict]:
    """JSON events of a chat stream. Raises on an error event or an early end."""
    finished = False
    while live():
        raw = resp.readline()
        if not raw:
            break
        line = raw.decode("utf-8", errors="replace").strip()
        if line.startswith("error:"):
            raise LlamaServerError(f"stream error: {line[6:].strip()[:400]}")
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            return
        try:
            evt = json.loads(data)
        except json.JSONDecodeError:
            continue
        if not isinstance(evt, dict):
            continue
        if evt.get("error"):
            raise LlamaServerError(f"stream error: {str(evt['error'])[:400]}")
        if any(c.get("finish_reason") for c in evt.get("choices") or []):
            finished = True
        yield evt
    if not finished and live():
        raise LlamaServerError("stream ended before the reply was complete")


def strip_think(text: str) -> str:
    t = THINK_RE.sub("", text or "")
    t = t.replace(THINK_OPEN, "").replace(THINK_CLOSE, "")
    return t.strip()


def split_think_stream(buf: str) -> tuple[str, str]:
    """Hold tokens that are inside an unclosed <think> block, or a half tag."""
    out: list[str] = []
    rest = buf
    while True:
        start = rest.find(THINK_OPEN)
        if start < 0:
            break
        out.append(rest[:start])
        end = rest.find(THINK_CLOSE, start)
        if end < 0:
            return rest[start:], "".join(out)
        rest = rest[end + len(THINK_CLOSE) :]
    cut = rest.rfind("<")
    tail = rest[cut:] if cut >= 0 else ""
    if not (tail and (THINK_OPEN.startswith(tail) or THINK_CLOSE.startswith(tail))):
        tail = ""
    out.append(rest[: len(rest) - len(tail)])
    return tail, "".join(out)


def apply_llama_timings(stats: StreamStats, evt: dict) -> None:
    usage = evt.get("usage") or {}
    if isinstance(usage, dict):
        prompt = usage.get("prompt_tokens")
        comp = usage.get("completion_tokens")
        if prompt:
            stats.prompt_tokens = int(prompt)
        if comp:
            stats.tokens = int(comp)
    timings = evt.get("timings") or {}
    if not isinstance(timings, dict):
        return
    if timings.get("prompt_n"):
        stats.prompt_tokens = int(timings["prompt_n"])
    if timings.get("prompt_ms"):
        stats.prompt_ms = float(timings["prompt_ms"])
    if timings.get("predicted_ms"):
        stats.predicted_ms = float(timings["predicted_ms"])
    n = timings.get("predicted_n") or timings.get("predicted_tokens")
    if n:
        stats.tokens = int(n)
    tps = (
        timings.get("predicted_per_second")
        or timings.get("predicted_n_per_second")
        or timings.get("tokens_predicted_per_second")
    )
    if tps:
        stats.tok_s = float(tps)
