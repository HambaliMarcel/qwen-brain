"""Speech output: the sinks a reply is fed into, and the engines behind them."""

from __future__ import annotations

import base64
import json
import os
import struct
import subprocess
import tempfile
import threading
from collections import deque
from pathlib import Path
from typing import Callable, Optional, Protocol
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from .config import BrainConfig, is_loopback
from .echo import EchoFilter
from .speech_text import SentenceCutter, clean_for_speech, guess_language

_HELPER = Path(__file__).with_name("windows_voice.ps1")
_SYNTH_TIMEOUT_SEC = 30.0


class SpeechError(RuntimeError):
    pass


class TtsSink(Protocol):
    def on_token(self, token: str) -> None: ...

    def flush(self) -> None: ...

    def cancel(self) -> None: ...

    def busy(self) -> bool: ...

    def close(self) -> None: ...


class Engine(Protocol):
    def start(self) -> None: ...

    def synth(self, text: str, lang: str) -> bytes: ...

    def close(self) -> None: ...


class NullTts:
    """Text only."""

    def on_token(self, token: str) -> None:
        return None

    def flush(self) -> None:
        return None

    def cancel(self) -> None:
        return None

    def busy(self) -> bool:
        return False

    def close(self) -> None:
        return None


class WindowsVoice:
    """The voices that come with Windows, through one helper kept running."""

    def __init__(self, voice: str = "", command: Optional[list[str]] = None):
        self.voice = voice
        system = os.environ.get("SystemRoot", r"C:\Windows")
        self.command = command or [
            str(Path(system) / "System32" / "WindowsPowerShell" / "v1.0" / "powershell.exe"),
            "-NoProfile",
            "-NonInteractive",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(_HELPER),
        ]
        self._proc: Optional[subprocess.Popen] = None
        self._lock = threading.Lock()
        self._closed = False

    def start(self) -> None:
        """Launch and make one silent line, so the first sentence does not wait."""
        self.synth("ok", "")

    def _launch(self) -> None:
        with self._lock:
            if self._closed or (self._proc and self._proc.poll() is None):
                return
            self._proc = subprocess.Popen(
                self.command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                # Its own hidden console: Ctrl+C and code page changes stay ours.
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )

    def synth(self, text: str, lang: str) -> bytes:
        self._launch()
        proc = self._proc
        if proc is None:
            raise SpeechError("the speech helper is closed")
        # json.dumps escapes everything outside ASCII, so no code page matters.
        request = json.dumps({"text": text, "lang": lang, "voice": self.voice}) + "\n"
        timer = threading.Timer(_SYNTH_TIMEOUT_SEC, proc.kill)
        timer.start()
        try:
            proc.stdin.write(request.encode("ascii"))
            proc.stdin.flush()
            reply = proc.stdout.readline().decode("utf-8", errors="replace").strip()
        except (OSError, ValueError) as e:
            raise SpeechError(f"the speech helper stopped: {e}") from e
        finally:
            timer.cancel()
        if not reply:
            raise SpeechError("the speech helper stopped")
        if reply.startswith("ERR "):
            raise SpeechError(reply[4:])
        return base64.b64decode(reply)

    def close(self) -> None:
        self._closed = True
        proc = self._proc
        if proc is None:
            return
        proc.kill()
        proc.wait(timeout=5.0)
        for pipe in (proc.stdin, proc.stdout):
            try:
                pipe.close()
            except OSError:
                pass


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


class HttpVoice:
    """A local speech server that answers with a WAV file."""

    def __init__(self, url: str, voice: str = "", allow_lan: bool = False):
        parts = urlsplit(url)
        if parts.scheme not in {"http", "https"} or not parts.hostname:
            raise SpeechError("--tts http needs --tts-url or QWEN_BRAIN_TTS_URL, for example http://127.0.0.1:PORT/tts")
        if not allow_lan and not is_loopback(parts.hostname):
            raise SpeechError("--tts-url is not loopback. Add --allow-lan to send reply text to it.")
        self.url = url
        self.voice = voice
        self.openai = parts.path.rstrip("/").endswith("/v1/audio/speech")
        # No proxy and no redirect: the text goes to this address only.
        self._opener = build_opener(ProxyHandler({}), _NoRedirect)

    def start(self) -> None:
        return None

    def synth(self, text: str, lang: str) -> bytes:
        body = (
            {"model": "tts-1", "input": text, "voice": self.voice or "alloy", "response_format": "wav"}
            if self.openai
            else {"text": text}
        )
        req = Request(self.url, data=json.dumps(body).encode("utf-8"), headers={"Content-Type": "application/json"})
        try:
            with self._opener.open(req, timeout=_SYNTH_TIMEOUT_SEC) as resp:
                return resp.read()
        except OSError as e:
            raise SpeechError(f"speech server: {e}") from e

    def close(self) -> None:
        return None


def wav_seconds(wav: bytes) -> float:
    """Length of a WAV file, also when the header overstates the data size."""
    if wav[:4] != b"RIFF" or wav[8:12] != b"WAVE":
        raise SpeechError("the speech engine did not return a WAV file")
    pos, rate = 12, 0
    while pos + 8 <= len(wav):
        name, size = wav[pos : pos + 4], struct.unpack_from("<I", wav, pos + 4)[0]
        if name == b"fmt " and pos + 20 <= len(wav):
            rate = struct.unpack_from("<I", wav, pos + 16)[0]
        elif name == b"data" and rate:
            return min(size, len(wav) - pos - 8) / rate
        pos += 8 + size + (size & 1)
    raise SpeechError("the WAV file has no sound data")


class WinsoundPlayer:
    """Play in the background from a file, which is the form that can be stopped."""

    def __init__(self) -> None:
        self._dir = tempfile.TemporaryDirectory(prefix="qwen-brain-", ignore_cleanup_errors=True)
        self._count = 0

    def play(self, wav: bytes) -> None:
        import winsound

        # Two names are enough: the other one has finished playing.
        self._count += 1
        path = Path(self._dir.name) / f"{self._count % 2}.wav"
        path.write_bytes(wav)
        winsound.PlaySound(str(path), winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_NODEFAULT)

    def stop(self) -> None:
        import winsound

        winsound.PlaySound(None, 0)

    def close(self) -> None:
        self._dir.cleanup()


class Speaker:
    """Speaks a streamed reply. The next piece is made while one plays."""

    def __init__(
        self,
        engine: Engine,
        echo: EchoFilter,
        on_error: Callable[[str], None],
        player=None,
    ):
        self.engine = engine
        self.echo = echo
        self.on_error = on_error
        self.player = player or WinsoundPlayer()
        self._cutter = SentenceCutter()
        self._lang = ""
        self._texts: deque[tuple[str, str]] = deque()
        self._sounds: deque[tuple[str, bytes]] = deque()
        self._making = False
        self._playing = False
        self._epoch = 0  # bumped by cancel(); older work is thrown away
        self._closed = False
        self._reported = False
        self._cond = threading.Condition()
        for target in (self._make, self._play):
            threading.Thread(target=target, name="brain-speech", daemon=True).start()

    def on_token(self, token: str) -> None:
        with self._cond:
            self._queue(self._cutter.feed(token))

    def flush(self) -> None:
        with self._cond:
            self._queue(self._cutter.flush())
            self._lang = ""

    def _queue(self, pieces: list[str]) -> None:
        for piece in pieces:
            text = clean_for_speech(piece)
            if text:
                # One voice per reply: keep the first language that is clear.
                self._lang = self._lang or guess_language(text)
                self._texts.append((text, self._lang))
        self._cond.notify_all()

    def cancel(self) -> None:
        with self._cond:
            self._epoch += 1
            self._cutter.reset()
            self._lang = ""
            self._texts.clear()
            self._sounds.clear()
            if self._playing:
                self._playing = False
                self.player.stop()
            self.echo.stopped()
            self._cond.notify_all()

    def busy(self) -> bool:
        with self._cond:
            return bool(self._texts or self._sounds or self._making or self._playing)

    def wait(self, timeout: float) -> bool:
        """True once everything queued has been spoken."""
        with self._cond:
            return self._cond.wait_for(
                lambda: not (self._texts or self._sounds or self._making or self._playing), timeout
            )

    def close(self) -> None:
        self.cancel()
        with self._cond:
            self._closed = True
            self._cond.notify_all()
        self.engine.close()
        self.player.close()

    def _quiet_if_done(self) -> None:
        # Between two pieces of one reply the voice counts as still speaking.
        if not (self._playing or self._sounds or self._texts or self._making):
            self.echo.stopped()

    def _fail(self, error: Exception) -> None:
        if not self._reported:
            self._reported = True
            self.on_error(f"no speech: {error}")

    def _make(self) -> None:
        try:
            self.engine.start()  # so the first sentence does not wait for it
        except Exception as e:
            self._fail(e)
        while True:
            with self._cond:
                self._cond.wait_for(lambda: self._closed or (self._texts and not self._sounds))
                if self._closed:
                    return
                text, lang = self._texts.popleft()
                epoch = self._epoch
                self._making = True
            wav = b""
            try:
                wav = self.engine.synth(text, lang)
            except Exception as e:
                if not self._closed:
                    self._fail(e)
            with self._cond:
                self._making = False
                if wav and epoch == self._epoch:
                    self._sounds.append((text, wav))
                self._quiet_if_done()
                self._cond.notify_all()

    def _play(self) -> None:
        while True:
            with self._cond:
                self._cond.wait_for(lambda: self._closed or self._sounds)
                if self._closed:
                    return
                text, wav = self._sounds.popleft()
                epoch = self._epoch
                try:
                    seconds = wav_seconds(wav)
                    self.echo.started(text)
                    self._playing = True
                    self.player.play(wav)
                except Exception as e:
                    self._fail(e)
                    seconds = 0.0
                self._cond.notify_all()
                # A little extra: the sound starts after PlaySound returns.
                self._cond.wait_for(lambda: epoch != self._epoch or self._closed, timeout=seconds and seconds + 0.1)
                if epoch == self._epoch:
                    self._playing = False
                    self._quiet_if_done()
                    self._cond.notify_all()


def make_tts(cfg: BrainConfig, echo: EchoFilter, on_error: Callable[[str], None]) -> TtsSink:
    engine = make_engine(cfg)
    return NullTts() if engine is None else Speaker(engine, echo, on_error)


def make_engine(cfg: BrainConfig) -> Optional[Engine]:
    mode = (cfg.tts or "off").strip().lower()
    if mode == "off":
        return None
    if mode == "windows":
        return WindowsVoice(cfg.tts_voice)
    if mode == "http":
        return HttpVoice(cfg.tts_url, cfg.tts_voice, cfg.allow_lan)
    raise SpeechError(f"unknown speech engine {cfg.tts!r}: use off, windows or http")
