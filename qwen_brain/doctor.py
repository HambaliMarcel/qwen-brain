"""`doctor`: one line per thing `listen` needs, with what to do when it is missing."""

from __future__ import annotations

import socket
from urllib.parse import urlsplit

from .config import BrainConfig, is_loopback
from .server import health, resolve_paths
from .tts import make_engine, wav_seconds


def _answers(host: str, port: int) -> bool:
    try:
        with socket.create_connection((host, port), timeout=2.0):
            return True
    except (OSError, ValueError, OverflowError):
        return False


def _speech_problem(cfg: BrainConfig) -> str:
    """Empty when the engine returns sound. Nothing is played."""
    engine = None
    try:
        engine = make_engine(cfg)
        if engine:
            wav_seconds(engine.synth("OK", ""))
        return ""
    except Exception as e:
        return str(e)
    finally:
        if engine:
            engine.close()


def checks(cfg: BrainConfig):
    """(name, ok, needed, what to do). A check that is not needed cannot fail the run."""
    exe, model = resolve_paths(cfg)
    running = health(cfg.url)
    # With the server already up, its files are not needed from here.
    yield "llama-server program", exe.is_file(), not running, (
        f"not found: {exe}. Set LLAMA_SERVER to the program or put it on PATH."
    )
    yield "model file", model.is_file(), not running, f"not found: {model}. Set QWEN_BRAIN_MODEL to the GGUF file."
    yield "brain server", running, True, (
        f"no answer at {cfg.url}. Run `python -m qwen_brain serve`, or use --start-server."
    )
    yield "ASR bus", _answers(cfg.stt_host, cfg.stt_port), True, (
        f"no answer at {cfg.stt_host}:{cfg.stt_port}. Start the qwen3-asr-stream integrator."
    )
    if cfg.backend == "hermes":
        try:
            parts = urlsplit(cfg.hermes_api)
            host, port = parts.hostname or "", parts.port or (443 if parts.scheme == "https" else 80)
        except ValueError:
            host, port = "", 0
        yield "Hermes address", bool(host) and _answers(host, port), True, (
            f"no answer at {cfg.hermes_api}. Start the Hermes gateway or set HERMES_API."
        )
        sendable = cfg.allow_lan or is_loopback(host)
        yield "Hermes key", bool(cfg.hermes_api_key) and sendable, True, (
            "not set. Set HERMES_API_KEY or API_SERVER_KEY."
            if not cfg.hermes_api_key
            else "not sent to a non-loopback address. Add --allow-lan."
        )
    problem = _speech_problem(cfg)
    yield f"speech ({cfg.tts})", not problem, True, problem


def run_doctor(cfg: BrainConfig) -> int:
    failed = 0
    for name, ok, needed, advice in checks(cfg):
        if ok:
            print(f"{name}: OK")
        elif needed:
            failed = 1
            print(f"{name}: {advice}")
        else:
            print(f"{name}: {advice} (only needed to start the server)")
    return failed
