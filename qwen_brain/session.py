"""Turn policy + live loop: a finished spoken line gets a streamed reply."""

from __future__ import annotations

import threading
from dataclasses import dataclass
from time import monotonic
from typing import Optional

from .answer import Answer
from .bus import SttBusClient
from .config import BrainConfig
from .echo import EchoFilter
from .events import (
    SttEvent,
    collapse_loops,
    is_command_text,
    is_degenerate,
    is_short_fragment,
    is_sound_tag,
    join_fragments,
    looks_complete,
    meaningfully_longer,
    same_turn,
    strip_already_sent,
    strip_language_leak,
)
from .hermes import make_brain
from .history import Conversation
from .llm import LlamaBrain, StreamStats
from .server import fetch_context
from .tts import TtsSink, make_tts
from .ui import BrainUI

STUCK_THINKING_SEC = 6.0
STUCK_ANSWER_SEC = 8.0
STALE_LIVE_SEC = 2.5
LIVE_STABLE_SEC = 0.12
HOLD_PAUSE_SEC = 1.50
STITCH_SEC = 1.35


@dataclass
class TurnPolicy:
    """Fire the brain when speech actually ends, not on syllable gaps.

    Hidden speculation may start after a short silence on a complete line.
    A visible YOU is only printed on LAST, or after a real hold with ASR idle.
    Speech and in-flight hops never start a turn.
    """

    eager: bool = True
    eager_silence_sec: float = 0.45
    revise_extra_chars: int = 8
    hold_silence_sec: float = HOLD_PAUSE_SEC
    sent_uid: int = -1
    sent_text: str = ""
    inflight_uid: int = -1

    def should_ask(self, ev: SttEvent) -> Optional[str]:
        if ev.type == "sound":
            return None
        text = strip_language_leak(ev.text or "")
        if not is_command_text(text):
            return None
        uid = ev.utterance_id
        if ev.type == "commit":
            if uid == self.sent_uid and same_turn(self.sent_text, text):
                if not meaningfully_longer(self.sent_text, text, extra=2):
                    return None
            return self._accept(uid, text)
        if not self.eager or ev.type != "live":
            return None
        if ev.speaking or ev.decoding:
            return None
        pause = float(ev.silence_sec)
        complete = looks_complete(text)
        if complete:
            if pause < self.eager_silence_sec:
                return None
        elif pause < self.hold_silence_sec:
            return None
        if uid == self.sent_uid and same_turn(self.sent_text, text):
            if not meaningfully_longer(self.sent_text, text, extra=self.revise_extra_chars):
                return None
        return self._accept(uid, text)

    def _accept(self, uid: int, text: str) -> str:
        self.sent_uid = uid
        self.sent_text = text
        self.inflight_uid = uid
        return text


@dataclass
class Job:
    """One request to the brain. Hidden until speech settles, then visible."""

    uid: int
    prompt: str
    trigger: str
    visible: bool
    fired_at: float  # 0 once nothing is being generated
    last_token_at: float = 0.0
    taken: bool = False
    dead: bool = False  # aborted or failed: its output is ignored
    remembered: bool = False  # brain.ask() puts it in the history itself
    draft: str = ""  # reply text that arrived while hidden
    result: Optional[tuple[str, StreamStats, float]] = None  # text, stats, e2e ms
    published: bool = False


class AssistantSession:
    def __init__(
        self,
        cfg: BrainConfig,
        brain: Optional[LlamaBrain] = None,
        tts: Optional[TtsSink] = None,
        conversation: Optional[Conversation] = None,
    ):
        self.cfg = cfg
        self.brain = brain or make_brain(cfg)
        self.ui = BrainUI()
        self.echo = EchoFilter()
        self.tts = tts or make_tts(cfg, self.echo, self.ui.note_warning)
        self.answer = Answer(self.tts, conversation, self.ui.note_warning)
        self.ui.ctx_max = int(cfg.ctx)
        self.policy = TurnPolicy(
            eager=cfg.eager,
            eager_silence_sec=cfg.eager_silence_sec,
            revise_extra_chars=int(cfg.eager_revise_chars),
            hold_silence_sec=HOLD_PAUSE_SEC,
        )
        self._turn: Optional[Job] = None
        self._stop = threading.Event()
        self._last_stt_at = 0.0
        self._stable_text = ""
        self._stable_at = 0.0
        self._shown_uid = -1
        self._shown_text = ""
        self._held = ""
        self._held_at = 0.0
        self._held_ev: Optional[SttEvent] = None
        # Guards all turn state. The event, worker and watchdog threads take it;
        # only brain.ask() runs outside it.
        self._state_lock = threading.RLock()

    def run(self) -> int:
        self.ui.backend = self.cfg.backend
        self.ui.model = self.cfg.model.name.replace(".gguf", "")
        self.ui.stt_endpoint = f"{self.cfg.stt_host}:{self.cfg.stt_port}"
        self.ui.llm_endpoint = self.cfg.url if self.cfg.backend == "llm" else self.cfg.hermes_api
        self.ui.banner(
            "brain",
            f"STT {self.ui.stt_endpoint}  ·  LLM {self.ui.llm_endpoint}  ·  {self.cfg.backend}",
        )
        saved = self.answer.conversation
        self.ui.note("SAVE", str(saved.path) if saved else "off, this conversation is not saved")
        if self.brain.history:
            self.ui.note("RESUME", f"{len(self.brain.history) // 2} earlier turns are in the context")
        threading.Thread(target=self._refresh_context, name="brain-ctx", daemon=True).start()
        threading.Thread(target=self._warm_brain, name="brain-warm", daemon=True).start()
        threading.Thread(target=self._watchdog, name="brain-watchdog", daemon=True).start()
        threading.Thread(target=self._worker, name="brain-worker", daemon=True).start()
        client = SttBusClient(
            self.cfg.stt_host,
            self.cfg.stt_port,
            on_status=self.ui.note_bus,
            on_idle=self.ui.heartbeat,
        )
        try:
            for ev in client.iter_events():
                if self._stop.is_set():
                    break
                try:
                    self._on_event(ev)
                except Exception as e:
                    self.ui.note_error(f"event dropped: {e!r}")
        except KeyboardInterrupt:
            pass
        finally:
            self._stop.set()
            self.brain.cancel()
            self.tts.close()
            client.stop()
            self.ui.close()
        return 0

    def _warm_brain(self) -> None:
        # First real turn otherwise pays ~1 s to prefill the system prompt.
        if self.cfg.backend != "llm":
            return
        try:
            if self.brain.ready() and self._turn is None:
                self.brain.warm()
        except Exception:
            pass

    def _watchdog(self) -> None:
        while not self._stop.wait(0.25):
            self._tick(monotonic())

    def _tick(self, now: float) -> None:
        with self._state_lock:
            self.ui.heartbeat()
            if self._last_stt_at and (now - self._last_stt_at) > STALE_LIVE_SEC:
                if self.ui.status not in {"THINKING", "ANSWERING"} and self.ui.live:
                    self.ui.set_live("")
            job = self._turn
            if job and job.fired_at:
                if self.ui.status == "THINKING" and (now - job.fired_at) >= STUCK_THINKING_SEC:
                    self._reset_stuck(f"thinking >{int(STUCK_THINKING_SEC)}s, reset")
                elif self.ui.status == "ANSWERING":
                    if (now - (job.last_token_at or job.fired_at)) >= STUCK_ANSWER_SEC:
                        self._reset_stuck(f"answer stalled >{int(STUCK_ANSWER_SEC)}s, reset")
            self._maybe_flush_held(now)

    def _abort_job(self) -> None:
        self.brain.cancel()
        self.answer.stop()
        self.policy.inflight_uid = -1
        if self._turn:
            self._turn.dead = True
            self._turn.fired_at = 0.0

    def _reset_stuck(self, msg: str) -> None:
        self._abort_job()
        self.ui.note_stuck(msg)

    def _worker(self) -> None:
        while not self._stop.is_set():
            with self._state_lock:
                job = self._turn
                if job and not (job.taken or job.dead):
                    job.taken = True
                else:
                    job = None
            if job is None:
                self._stop.wait(0.012)
                continue
            self._execute(job)

    def _note_sound(self, ev: SttEvent) -> None:
        event = (ev.event or "").strip().strip("[]")
        if not event:
            return
        self.ui.note_sound(event, score=ev.event_score)

    def _ingest_fragment(self, text: str, ev: SttEvent) -> None:
        """Collect breath-sized LAST pieces until the singer actually stops."""
        body = strip_language_leak(text)
        if not self._held:
            if self._already_shown(ev.utterance_id, body):
                return
            if ev.utterance_id == self.policy.sent_uid and same_turn(self.policy.sent_text, body):
                if not meaningfully_longer(self.policy.sent_text, body, extra=2):
                    return
        joined = join_fragments(self._held, body) if self._held else body
        self._held = joined
        self._held_at = monotonic()
        self._held_ev = ev
        if self.ui.status not in {"THINKING", "ANSWERING"}:
            # Live line only: set_you would print a YOU row per held piece.
            self.ui.set_live(joined)
            self.ui.set_status("LISTENING", "holding line")
        if joined and not is_short_fragment(joined) and looks_complete(joined):
            self._flush_held_turn()

    def _flush_held_turn(self) -> None:
        text = strip_language_leak(self._held)
        ev = self._held_ev
        self._held = ""
        self._held_at = 0.0
        self._held_ev = None
        if not text or ev is None:
            return
        self._finalize_visible(text, ev, "commit")

    def _maybe_flush_held(self, now: float) -> None:
        if not self._held:
            return
        if self.ui.metrics.speaking:
            return
        if self.ui.status in {"THINKING", "ANSWERING"}:
            return
        if (now - self._held_at) < STITCH_SEC:
            return
        self._flush_held_turn()

    def _already_shown(self, uid: int, text: str) -> bool:
        if uid < 0 or uid != self._shown_uid:
            return False
        return same_turn(self._shown_text, text)

    def _mark_shown(self, uid: int, text: str) -> None:
        self._shown_uid = uid
        self._shown_text = text

    def _finalize_visible(self, text: str, ev: SttEvent, trigger: str) -> None:
        if not is_command_text(text):
            return
        if self._already_shown(ev.utterance_id, text):
            return
        prompt = strip_language_leak(text)
        job = self._turn
        same_speculation = (
            job is not None
            and not job.dead
            and job.uid == ev.utterance_id
            and ev.utterance_id == self.policy.sent_uid
            and same_turn(self.policy.sent_text, text)
            and not meaningfully_longer(self.policy.sent_text, text, extra=2)
        )
        self.policy._accept(ev.utterance_id, text)
        self._mark_shown(ev.utterance_id, text)
        if same_speculation:
            self._promote(job, prompt)
        else:
            self._start_reply(prompt, trigger, uid=ev.utterance_id, publish=True)
        self.ui.event_label = ""

    def _trigger_name(self, ev: SttEvent) -> str:
        if ev.type == "commit":
            return "commit"
        if ev.speaking:
            return "live"
        return "eager"

    def _refresh_context(self) -> None:
        if self.cfg.backend != "llm":
            return
        try:
            used, n_ctx = fetch_context(self.cfg.url, fallback_ctx=max(2048, int(self.cfg.ctx or 3072)))
            if used <= 0:
                used = int(self.ui.prompt_tokens) + int(self.ui.tokens)
            self.ui.set_context(used, n_ctx)
        except Exception:
            pass

    def _should_barge(self, ev: SttEvent) -> bool:
        if self.policy.inflight_uid < 0:
            return False
        live = strip_language_leak(ev.text or "")
        # While the voice is audible only words count: noise may be the voice.
        if ev.utterance_id != self.policy.inflight_uid:
            return is_command_text(live) or not self.echo.audible()
        if not is_command_text(live):
            return False
        return not same_turn(self.policy.sent_text, live)

    def _talked_over(self, uid: int, text: str) -> bool:
        """Stop the voice when the user says something new."""
        if not (is_command_text(text) and self.tts.busy()):
            return False
        sent = self.policy.sent_text
        if uid == self.policy.sent_uid and same_turn(sent, text):
            if not meaningfully_longer(sent, text, extra=self.policy.revise_extra_chars):
                return False  # still the line being answered
        self.answer.stop()
        return True

    def _on_event(self, ev: SttEvent) -> None:
        with self._state_lock:
            self._apply_event(ev)

    def _apply_event(self, ev: SttEvent) -> None:
        self._last_stt_at = monotonic()
        m = self.ui.metrics
        m.utterance_id = ev.utterance_id
        m.silence_sec = ev.silence_sec
        m.speaking = ev.speaking
        if ev.language:
            self.ui.language = ev.language
        if ev.event:
            self._note_sound(ev)
        elif ev.display:
            if is_sound_tag(ev.display) or is_sound_tag(ev.text):
                inner = (ev.display or ev.text).strip()[1:-1].strip()
                if inner:
                    ev.event = inner
                    self._note_sound(ev)
        live_text = strip_language_leak(ev.text or "")
        collapsed, looped = collapse_loops(live_text)
        if looped:
            if is_degenerate(live_text):
                # ASR decoder spiral. Never a 27B turn; also never a barge-in.
                if self.ui.status not in {"THINKING", "ANSWERING"}:
                    self.ui.set_status("LISTENING", "asr loop dropped")
                return
            live_text = collapsed
            ev.text = collapsed
        if is_command_text(live_text):
            heard = self.echo.hear(live_text, ev.utterance_id)
            if heard is None:
                return  # our own voice: no turn, no barge-in
            live_text = ev.text = heard
        if ev.type == "commit":
            # LAST re-sends the grown paragraph; answer only the unseen part.
            for prev in (self._shown_text, self.policy.sent_text):
                if same_turn(prev, live_text):
                    # Same line grown or repeated: promotion/dedupe below.
                    break
                tail = strip_already_sent(prev, live_text)
                if tail and tail != live_text:
                    live_text = tail
                    ev.text = tail
                    break
        if ev.type == "live" and live_text != self._stable_text:
            self._stable_text = live_text
            self._stable_at = monotonic()
        busy = self.ui.status in {"THINKING", "ANSWERING"}
        if ev.type == "live":
            cut = ev.speaking and self._talked_over(ev.utterance_id, live_text)
            if ev.speaking and self._should_barge(ev):
                job = self._turn
                cut = cut or bool(job and job.visible and not job.published)
                self._abort_job()
            elif not busy:
                if ev.speaking:
                    self.ui.set_status("SPEAKING", ev.language or "mix")
                elif ev.decoding:
                    self.ui.set_status("LISTENING", "STT decoding")
                else:
                    self.ui.set_status("LISTENING", ev.language or "ears on")
            if cut:
                self.ui.note_cut("barge-in")
        event_only = (
            (bool(ev.event) or is_sound_tag(live_text) or is_sound_tag(ev.display))
            and not is_command_text(live_text)
        )
        if event_only:
            # Room noise stays on STATUS and never starts a turn.
            return
        if ev.type == "commit" and is_command_text(live_text):
            if self._held or is_short_fragment(live_text):
                self._ingest_fragment(live_text, ev)
                return
            self._finalize_visible(live_text, ev, "commit")
            return
        if (
            ev.type == "live"
            and not ev.speaking
            and not ev.decoding
            and is_command_text(live_text)
            and (self._held or is_short_fragment(live_text))
        ):
            need = (
                self.policy.eager_silence_sec
                if looks_complete(live_text)
                else HOLD_PAUSE_SEC
            )
            if float(ev.silence_sec) >= need:
                self._ingest_fragment(live_text, ev)
                return
        if ev.type == "live" and ev.speaking and looks_complete(live_text):
            if (monotonic() - self._stable_at) < LIVE_STABLE_SEC:
                return
        prompt = self.policy.should_ask(ev)
        if prompt:
            if is_short_fragment(prompt):
                self._ingest_fragment(prompt, ev)
                return
            visible = ev.type == "commit" or (
                not ev.speaking
                and not ev.decoding
                and float(ev.silence_sec) >= HOLD_PAUSE_SEC
            )
            if visible and ev.type != "commit" and self._shown_uid == ev.utterance_id:
                return
            self._start_reply(
                strip_language_leak(prompt),
                self._trigger_name(ev),
                uid=ev.utterance_id,
                publish=visible,
            )
            return
        finished_hold = (
            ev.type == "live"
            and not ev.speaking
            and not ev.decoding
            and float(ev.silence_sec) >= HOLD_PAUSE_SEC
            and is_command_text(live_text)
        )
        if finished_hold:
            if self._held or is_short_fragment(live_text):
                self._ingest_fragment(live_text, ev)
                return
            self._finalize_visible(live_text, ev, "eager")

    def _start_reply(
        self,
        prompt: str,
        trigger: str,
        *,
        uid: int,
        publish: bool,
    ) -> None:
        self.brain.cancel()
        self.answer.begin()
        self._turn = Job(uid, prompt, trigger, visible=publish, fired_at=monotonic())
        self.ui.trigger = trigger
        self.ui.brain = ""
        if publish:
            self._mark_shown(uid, prompt)
            self.ui.set_you(prompt)
        self.ui.ttft_ms = 0.0
        self.ui.total_ms = 0.0
        self.ui.decode_ms = 0.0
        self.ui.e2e_ms = 0.0
        self.ui.tok_s = 0.0
        hint = "final · first token…" if publish else "speculating"
        self.ui.set_status("THINKING", hint)

    def _promote(self, job: Job, prompt: str) -> None:
        """Make the hidden generation the visible one once speech settles."""
        job.visible = True
        job.prompt = prompt
        self._mark_shown(job.uid, prompt)
        self.ui.trigger = "commit"
        self.ui.set_you(prompt)
        if job.published:
            self.policy.inflight_uid = -1
            return
        self.answer.begin()
        self.answer.say(job.draft)
        if job.result:
            self._publish(job)
        else:
            self.ui.set_status("THINKING", "final · using speculative result")

    def _execute(self, job: Job) -> None:
        with self._state_lock:
            if job is not self._turn or job.dead:
                return
            job.remembered = job.visible
            prompt = job.prompt
            ticket = self.brain.ticket()

        def on_token(delta: str, stats: StreamStats) -> None:
            with self._state_lock:
                if job is not self._turn or job.dead:
                    return
                job.last_token_at = monotonic()
                if not job.visible:
                    job.draft += delta
                    return
                self.answer.say(delta)
                self.ui.on_stream(delta, stats, e2e_ms=(monotonic() - job.fired_at) * 1000.0)

        try:
            text, stats = self.brain.ask(
                prompt,
                on_token=on_token,
                remember=job.remembered,
                gen=ticket,
            )
        except Exception as e:
            with self._state_lock:
                if job is not self._turn or job.dead:
                    return
                job.dead = True
                job.fired_at = 0.0
                if job.visible:
                    self.answer.stop()
                    self.ui.note_error(str(e))
                self.ui.set_status("LISTENING", "error")
                self.policy.inflight_uid = -1
            return
        with self._state_lock:
            if job is not self._turn or job.dead:
                return
            job.result = (text, stats, (monotonic() - job.fired_at) * 1000.0)
            if job.visible:
                self._publish(job)
            else:
                job.fired_at = 0.0
                self.ui.set_status("LISTENING", "draft ready")

    def _publish(self, job: Job) -> None:
        """Show, remember, speak and save a finished visible reply. Once."""
        text, stats, e2e = job.result
        job.published = True
        job.fired_at = 0.0
        self.policy.inflight_uid = -1
        if text and not job.remembered:
            self.brain.remember_turn(job.prompt, text)
        self.ui.metrics.record_turn(
            trigger=job.trigger,
            ttft_ms=stats.first_token_ms,
            gen_ms=stats.total_ms,
            e2e_ms=e2e,
            tok_s=stats.tok_s,
            cancelled=stats.cancelled,
        )
        self.ui.note_reply(text, stats, e2e_ms=e2e, trigger=job.trigger)
        threading.Thread(target=self._refresh_context, name="brain-ctx", daemon=True).start()
        if stats.cancelled:
            self.answer.stop()
            self.ui.set_status("LISTENING", "cancelled")
        else:
            self.answer.finish(job.prompt, text)
            self.ui.set_status(
                "LISTENING",
                f"ttft {stats.first_token_ms:.0f}ms  {stats.tok_s:.0f} tok/s",
            )
