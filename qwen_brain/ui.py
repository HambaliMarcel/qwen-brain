"""STATUS header + append-only Cindy-style YOU / BRAIN turns.

Only finalized YOU / BRAIN pairs are printed. The normal terminal screen is
used so Windows Terminal keeps native mouse-wheel and PageUp scrollback.
"""

from __future__ import annotations

import shutil
import sys
import textwrap
import threading
import time
from datetime import datetime

from .events import canonical_turn
from .llm import StreamStats
from .metrics import SessionMetrics
from .window import apply_light_terminal, console_width

CSI = "\x1b["
RESET = f"{CSI}0m"
PAPER = f"{CSI}107;34m"
NAVY = f"{CSI}34m"
NAVY_B = f"{CSI}1;34m"
YOU_C = f"{CSI}30m"  # black committed words on paper
BRAIN_C = f"{CSI}34m"
WARN = f"{CSI}31m"
DIM = f"{CSI}2;34m"

SHOW = f"{CSI}?25h"
SAVE = "\x1b7"
RESTORE = "\x1b8"
HOME = f"{CSI}H"
CLEAR = f"{CSI}2J"
EL = f"{CSI}2K"

HEADER_ROWS = 11
SCROLL_TOP = 12


def enable_windows_vt() -> None:
    apply_light_terminal("brain")


def _ms(v: float) -> str:
    if v <= 0:
        return "-"
    if v < 1000:
        return f"{v:.0f}ms"
    return f"{v / 1000.0:.2f}s"


def _num(v: float, unit: str = "") -> str:
    if v <= 0:
        return "-"
    body = f"{v:.0f}" if v >= 10 else f"{v:.1f}"
    return body + unit


def _ctx_bar(used: int, total: int, width: int = 12) -> str:
    if total <= 0:
        return "-"
    frac = min(1.0, max(0.0, used / float(total)))
    n = int(round(width * frac))
    return ("█" * n) + ("░" * (width - n))


def _now() -> str:
    return datetime.now().strftime("%H:%M:%S")


class BrainUI:
    def __init__(self) -> None:
        self._started = False
        self.title = "BRAIN"
        self.detail = "live STT -> local 27B"
        self.status = "WAITING"
        self.hint = "waiting for STT bus"
        self.live = ""
        self.you = ""
        self.brain = ""
        self.backend = "llm"
        self.model = "Qwen3.8-27B"
        self.stt_endpoint = ""
        self.llm_endpoint = ""
        self.language = ""
        self.event_label = ""
        self.trigger = ""
        self.ttft_ms = 0.0
        self.total_ms = 0.0
        self.decode_ms = 0.0
        self.e2e_ms = 0.0
        self.prompt_ms = 0.0
        self.tok_s = 0.0
        self.tokens = 0
        self.prompt_tokens = 0
        self.chars = 0
        self.ctx_used = 0
        self.ctx_max = 3072
        self.metrics = SessionMetrics()
        self._lock = threading.RLock()
        self._last_header = 0.0
        self._last_brain_row = 0.0
        self._lat_stamp = ""
        self._header_sig = ""
        self._rows = 42
        self._cols = 56
        self._brain_streaming = False
        self._last_beat = 0.0
        self._lat_text = "ttft -  gen -  tok/s -  e2e -  ctx -"
        self._last_row = ("", "")

    def banner(self, title: str, detail: str) -> None:
        apply_light_terminal("brain")
        self.title = title.split("·")[0].strip().upper() or "BRAIN"
        self.detail = detail
        self._refresh_geom()
        sys.stdout.write(PAPER + SHOW + f"{CSI}r" + CLEAR + HOME)
        self._started = True
        self._set_scroll_region()
        self._goto(SCROLL_TOP, 1)
        self._paint_header(force=True)
        self._paint_lat(force=True)
        sys.stdout.flush()

    def _refresh_geom(self) -> None:
        try:
            cols, rows = shutil.get_terminal_size((console_width(), 42))
        except Exception:
            cols, rows = console_width(), 42
        self._cols = max(48, min(88, cols))
        self._rows = max(HEADER_ROWS + 4, rows)

    def _width(self) -> int:
        return max(48, min(88, self._cols - 1))

    def _lat_row(self) -> int:
        return self._rows

    def _log_bottom(self) -> int:
        return max(SCROLL_TOP, self._lat_row() - 1)

    def _log_height(self) -> int:
        return max(1, self._log_bottom() - SCROLL_TOP + 1)

    def _goto(self, row: int, col: int = 1) -> None:
        sys.stdout.write(f"{CSI}{row};{col}H")

    def _set_scroll_region(self) -> None:
        sys.stdout.write(f"{CSI}{SCROLL_TOP};{self._log_bottom()}r")

    def _with_fixed(self, fn) -> None:
        with self._lock:
            fn()
            sys.stdout.flush()

    def _line(self, text: str, color: str = NAVY) -> str:
        w = self._width()
        raw = (text or "").replace("\n", " ")
        if len(raw) < w:
            raw = raw + (" " * (w - len(raw)))
        else:
            raw = raw[: w - 1] + "…"
        return f"{EL}{PAPER}{color}{raw}{RESET}{PAPER}"

    def _prefix(self, stamp: str, label: str) -> str:
        return f"{stamp}  {label:<6}  "

    def _paint_header(self, force: bool = False) -> None:
        if not self._started:
            return
        now = time.perf_counter()
        if not force and (now - self._last_header) < 0.12:
            return
        self._refresh_geom()
        m = self.metrics
        pct = (100.0 * self.ctx_used / self.ctx_max) if self.ctx_max else 0.0
        sig = (
            self.status,
            self.hint,
            self.language,
            self.event_label,
            m.utterance_id,
            round(m.silence_sec, 1),
            round(self.ttft_ms),
            round(self.total_ms),
            round(self.tok_s),
            round(self.e2e_ms),
            self.tokens,
            self.prompt_tokens,
            self.ctx_used,
            self.ctx_max,
            m.turns,
            m.barge_ins,
            m.errors,
            int(m.uptime_s()),
            self._rows,
            self._cols,
        )
        if not force and sig == self._header_sig:
            return
        self._header_sig = sig
        self._last_header = now
        st = (self.status or "WAITING").upper()
        w = self._width()
        inner = w - 2

        def box_top(title: str) -> str:
            label = f" {title} "
            fill = max(0, inner - len(label) - 1)
            return f"{NAVY_B}┌{label}{'─' * fill}┐{RESET}{PAPER}"

        def box_bot() -> str:
            return f"{NAVY}└{'─' * inner}┘{RESET}{PAPER}"

        def row(content: str) -> str:
            vis = content
            if len(vis) < inner:
                vis = vis + (" " * (inner - len(vis)))
            else:
                vis = vis[: inner - 1] + "…"
            return f"{NAVY}│{RESET}{PAPER}{vis}{NAVY}│{RESET}{PAPER}"

        ev = f"  [{self.event_label}]" if self.event_label else ""
        lines = [
            f"{PAPER}{NAVY_B}  {self.title}{RESET}{PAPER}  {DIM}{self.detail}{RESET}{PAPER}",
            box_top("STATUS"),
            row(f" MODE  {st:<10}  {self.hint}"),
            row(f" LLM   {self.backend} {self.model}  {self.llm_endpoint}"),
            row(
                f" STT   {self.language or 'mix'}  uid {m.utterance_id}  "
                f"sil {m.silence_sec:.2f}s{ev}"
            ),
            row(
                f" TTFT  {_ms(self.ttft_ms)}  GEN {_ms(self.total_ms)}  "
                f"DEC {_ms(self.decode_ms)}  {_num(self.tok_s, ' tok/s')}"
            ),
            row(
                f" E2E   {_ms(self.e2e_ms)}  PREFILL {_ms(self.prompt_ms)}  "
                f"TOK {self.tokens or '-'} / {self.prompt_tokens or '-'}"
            ),
            row(
                f" CTX   {self.ctx_used}/{self.ctx_max}  {pct:.0f}%  "
                f"{_ctx_bar(self.ctx_used, self.ctx_max)}"
            ),
            row(
                f" TURNS {m.turns}  eager {m.eager_turns}  commit {m.commit_turns}  "
                f"cut {m.barge_ins}  err {m.errors}  up {m.uptime_s():.0f}s"
            ),
            row(
                f" AVG   ttft {_ms(m.avg_ttft_ms())}  gen {_ms(m.avg_gen_ms())}  "
                f"e2e {_ms(m.avg_e2e_ms())}  {_num(m.avg_tok_s(), ' tok/s')}"
            ),
            box_bot(),
        ]
        while len(lines) < HEADER_ROWS:
            lines.append(" " * w)

        def paint() -> None:
            sys.stdout.write(SAVE)
            self._set_scroll_region()
            for i, ln in enumerate(lines[:HEADER_ROWS], start=1):
                self._goto(i, 1)
                sys.stdout.write(EL + ln)
            sys.stdout.write(RESTORE)

        self._with_fixed(paint)

    def _lat_body(self) -> str:
        return (
            f"ttft {_ms(self.ttft_ms)}  gen {_ms(self.total_ms)}  "
            f"{_num(self.tok_s, ' tok/s')}  e2e {_ms(self.e2e_ms)}  "
            f"tok {self.tokens or '-'}/{self.prompt_tokens or '-'}  "
            f"ctx {self.ctx_used}/{self.ctx_max}"
            + (f"  {self.trigger}" if self.trigger else "")
        )

    def _paint_lat(self, force: bool = False) -> None:
        if not self._started:
            return
        text = self._lat_body()
        if not force and text == self._lat_text:
            return
        self._lat_text = text
        self._lat_stamp = _now()

        def paint() -> None:
            sys.stdout.write(SAVE)
            self._goto(self._lat_row(), 1)
            sys.stdout.write(
                self._line(f"{self._lat_stamp}  LAT     {text}", DIM)
            )
            sys.stdout.write(RESTORE)

        self._with_fixed(paint)

    def set_status(self, status: str, hint: str = "") -> None:
        self.status = status
        if hint:
            self.hint = hint
        self._paint_header()

    def set_live(self, text: str) -> None:
        # Live drafts stay hidden; only finished turns are printed.
        incoming = text or ""
        if incoming == self.live:
            return
        self.live = incoming
        self.metrics.stt_live_updates += 1

    def set_you(self, text: str) -> None:
        self.you = text or ""
        if self._started:
            self._append_log("YOU", self.you, YOU_C)

    def set_brain(self, text: str) -> None:
        body = (text or "").strip()
        if body:
            self.brain = body

    def on_stream(self, delta: str, stats: StreamStats, *, e2e_ms: float = 0.0) -> None:
        first_tok = not self._brain_streaming
        if self._brain_streaming:
            self.brain += delta
        else:
            self.brain = delta
        self._brain_streaming = True
        self.ttft_ms = stats.first_token_ms
        self.total_ms = stats.total_ms
        self.decode_ms = stats.decode_ms
        self.prompt_ms = stats.prompt_ms
        self.tok_s = stats.tok_s
        self.tokens = stats.tokens
        self.prompt_tokens = stats.prompt_tokens
        self.chars = stats.chars
        if e2e_ms:
            self.e2e_ms = e2e_ms
        if self.status != "ANSWERING":
            self.status = "ANSWERING"
            self.hint = "streaming"
        now = time.perf_counter()
        if first_tok or (now - self._last_brain_row) >= 0.05:
            self._last_brain_row = now
            self._paint_header()
            self._paint_lat()

    def update_gen(self, stats: StreamStats, *, e2e_ms: float = 0.0) -> None:
        self.ttft_ms = stats.first_token_ms
        self.total_ms = stats.total_ms
        self.decode_ms = stats.decode_ms
        self.prompt_ms = stats.prompt_ms
        self.tok_s = stats.tok_s
        self.tokens = stats.tokens
        self.prompt_tokens = stats.prompt_tokens
        self.chars = stats.chars
        if e2e_ms:
            self.e2e_ms = e2e_ms
        if stats.prompt_tokens or stats.tokens:
            used = int(stats.prompt_tokens) + int(stats.tokens)
            if used > self.ctx_used:
                self.ctx_used = used
        self._paint_header(force=True)
        self._paint_lat(force=True)

    def set_context(self, used: int, n_ctx: int) -> None:
        if n_ctx > 0:
            self.ctx_max = n_ctx
        if used >= 0:
            self.ctx_used = used
        self._paint_header()
        self._paint_lat()

    def note_reply(self, text: str, stats: StreamStats, *, e2e_ms: float, trigger: str) -> None:
        if text:
            self.brain = text
        self.trigger = trigger
        self.update_gen(stats, e2e_ms=e2e_ms)
        answer = (text or self.brain or "").strip()
        self._append_log("BRAIN", answer, BRAIN_C)
        self._paint_lat(force=True)
        self.you = ""
        self.live = ""
        self.brain = ""
        self._brain_streaming = False

    def note_sound(self, label: str, score: float = 0.0) -> None:
        event = (label or "").strip().strip("[]")
        if event:
            self.event_label = event

    def note_cut(self, reason: str = "barge-in") -> None:
        self.metrics.barge_ins += 1
        self.brain = ""
        self.you = ""
        self.live = ""
        self.hint = reason

    def note_error(self, msg: str) -> None:
        self.metrics.errors += 1
        self._brain_streaming = False
        self._append_log("ERROR", (msg or "").strip(), WARN)

    def note_stuck(self, msg: str) -> None:
        self.note_error("STUCK " + (msg or ""))
        self.status = "LISTENING"
        self.hint = "watchdog reset"
        self._paint_header(force=True)

    def heartbeat(self) -> None:
        if not self._started:
            return
        now = time.perf_counter()
        if now - self._last_beat < 0.45:
            return
        self._last_beat = now
        self._paint_header()

    def note_bus(self, msg: str) -> None:
        waiting = "waiting" in (msg or "").lower()
        if waiting:
            self.metrics.bus_reconnects += 1
            if self.status in {"WAITING", ""}:
                self.status = "WAITING"
                self.hint = msg
        elif self.status == "WAITING":
            self.status = "LISTENING"
            self.hint = "ears on"
        self._paint_header(force=True)

    def close(self, final: str = "") -> None:
        if self._started:
            sys.stdout.write(f"{CSI}r")
            sys.stdout.write(SHOW + RESET)
            self._started = False
            sys.stdout.flush()
        text = final or self.brain
        if text or self.you:
            print()
            print(f"YOU    {self.you}")
            print(f"BRAIN  {text}")
            print(f"LAT    {self._lat_body()}")
            print()

    def _append_log(self, label: str, text: str, color: str) -> None:
        """Append one wrapped record inside the scroll region, never onto LAT."""
        body = (text or "").replace("\n", " ").strip()
        if not body:
            return
        if "tok/s" in body and "e2e" in body:
            cut = body.find("tok/s")
            # LAT overlay leaked into the YOU line; keep the spoken words only.
            body = body[: max(0, cut - 4)].rstrip("0123456789.s ")
            body = body.strip()
            if not body:
                return
        canon = canonical_turn(body) or body.lower()
        # Only drop a repeat of the row just printed: "iya" can be said twice.
        if (label, canon) == self._last_row:
            return
        self._last_row = (label, canon)
        if not self._started:
            return
        stamp = _now()
        prefix = self._prefix(stamp, label)
        width = max(12, self._width() - len(prefix))
        chunks = textwrap.wrap(
            body,
            width=width,
            break_long_words=True,
            break_on_hyphens=False,
        ) or [body]
        with self._lock:
            if self._started:
                sys.stdout.write(SAVE)
                self._set_scroll_region()
                self._goto(self._log_bottom(), 1)
            for i, chunk in enumerate(chunks):
                lead = prefix if i == 0 else " " * len(prefix)
                sys.stdout.write(
                    f"{EL}{PAPER}{NAVY_B}{lead}{RESET}{PAPER}{color}{chunk}{RESET}{PAPER}\n"
                )
            if self._started:
                sys.stdout.write(RESTORE)
            sys.stdout.flush()
