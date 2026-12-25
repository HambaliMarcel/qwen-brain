"""CLI: python -m qwen_brain <serve|listen|chat|history|doctor>"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Optional

from .answer import Answer
from .config import BrainConfig, load_env_file
from .doctor import run_doctor
from .echo import EchoFilter
from .hermes import make_brain
from .history import Conversation, Turn, data_dir, list_ids, newest_id, path_of, read_turns
from .llm import LlamaBrain
from .server import LlamaServerError, build_server_cmd, ensure_server, health, start_server, wait_until_ready
from .session import AssistantSession
from .tts import SpeechError, make_engine, make_tts
from .ui import enable_windows_vt


def _cfg_from_args(args: argparse.Namespace) -> BrainConfig:
    cfg = BrainConfig.from_env()
    if getattr(args, "host", None):
        cfg.host = args.host
    if getattr(args, "port", None) is not None:
        cfg.port = int(args.port)
    if getattr(args, "model", None):
        cfg.model = Path(args.model)
    if getattr(args, "llama_server", None):
        cfg.llama_server = Path(args.llama_server)
    if getattr(args, "stt_host", None):
        cfg.stt_host = args.stt_host
    if getattr(args, "stt_port", None) is not None:
        cfg.stt_port = int(args.stt_port)
    if getattr(args, "backend", None):
        cfg.backend = str(args.backend).strip().lower()
    if getattr(args, "allow_lan", False):
        cfg.allow_lan = True
    if getattr(args, "no_eager", False):
        cfg.eager = False
    if getattr(args, "eager_silence", None) is not None:
        cfg.eager_silence_sec = float(args.eager_silence)
    if getattr(args, "max_tokens", None) is not None:
        cfg.max_tokens = int(args.max_tokens)
    if getattr(args, "tts", None):
        cfg.tts = args.tts
    if getattr(args, "tts_voice", None):
        cfg.tts_voice = args.tts_voice
    if getattr(args, "tts_url", None):
        cfg.tts_url = args.tts_url
    return cfg


def cmd_serve(args: argparse.Namespace) -> int:
    cfg = _cfg_from_args(args)
    cmd = build_server_cmd(cfg)
    print("Starting brain llama-server:")
    print(" ", " ".join(cmd))
    proc = start_server(cfg, new_console=not args.same_console)
    if args.same_console:
        return int(proc.wait() or 0)
    wait_until_ready(cfg.url, timeout=240.0)
    print(f"Ready at {cfg.url}  (PID {proc.pid})")
    print("Leave this process running. ASR stays on port 9999.")
    try:
        while proc.poll() is None:
            time.sleep(0.5)
    except KeyboardInterrupt:
        proc.terminate()
    return 0


def _open_conversation(args: argparse.Namespace, brain: LlamaBrain) -> Optional[Conversation]:
    """The file new turns go to, with --resume also loaded into the brain."""
    folder = data_dir()
    resumed = ""
    if args.resume:
        resumed = newest_id(folder) if args.resume == "newest" else args.resume
        if resumed:
            brain.load_turns([(t.you, t.brain) for t in read_turns(path_of(folder, resumed))])
            print(f"resumed {resumed}")
        else:
            print("nothing to resume, starting a new conversation")
    return None if args.no_save else Conversation(folder, resumed or "")


def cmd_listen(args: argparse.Namespace) -> int:
    cfg = _cfg_from_args(args)
    make_engine(cfg)  # a bad speech setting should fail before anything starts
    if args.start_server:
        ensure_server(cfg, start=True)
    elif cfg.backend == "llm" and not health(cfg.url):
        raise LlamaServerError(
            f"No brain llama-server at {cfg.url}. Run `python -m qwen_brain serve` "
            "or add --start-server."
        )
    brain = make_brain(cfg)
    conversation = _open_conversation(args, brain)
    return AssistantSession(cfg, brain=brain, conversation=conversation).run()


def _warn(message: str) -> None:
    print(f"\n{message}", file=sys.stderr)


def cmd_chat(args: argparse.Namespace) -> int:
    enable_windows_vt()
    cfg = _cfg_from_args(args)
    make_engine(cfg)
    if args.start_server:
        ensure_server(cfg, start=True)
    brain = make_brain(cfg)
    conversation = _open_conversation(args, brain)
    tts = make_tts(cfg, EchoFilter(), _warn)
    print(f"chat  {cfg.url if cfg.backend == 'llm' else cfg.hermes_api}  ({cfg.backend})")
    print(f"saved to {conversation.path}" if conversation else "this conversation is not saved")
    print("Type a line, empty line to quit.")
    try:
        _chat_loop(brain, Answer(tts, conversation, _warn))
    finally:
        tts.close()
    return 0


def _chat_loop(brain: LlamaBrain, answer: Answer) -> None:
    while True:
        try:
            line = input("you> ").strip()
        except (KeyboardInterrupt, EOFError):
            print()
            return
        if not line:
            return
        answer.begin()
        print("brain> ", end="", flush=True)
        streamed: list[str] = []

        def on_token(delta: str, stats=None) -> None:
            streamed.append(delta)
            sys.stdout.write(delta)
            sys.stdout.flush()
            answer.say(delta)

        try:
            text, stats = brain.ask(line, on_token=on_token)
        except KeyboardInterrupt:
            brain.cancel()
            answer.stop()
            print()
            continue
        if text and not streamed:
            sys.stdout.write(text)
        answer.finish(line, text)
        print(
            f"\n  ttft {stats.first_token_ms:.0f}ms  gen {stats.total_ms:.0f}ms  "
            f"{stats.tok_s:.0f} tok/s  tok {stats.tokens}"
        )


def cmd_history(args: argparse.Namespace) -> int:
    folder = data_dir()
    if args.delete:
        if not args.id:
            raise FileNotFoundError("--delete needs a conversation ID")
        path_of(folder, args.id).unlink()
        print(f"deleted {args.id}")
    elif args.id:
        for turn in read_turns(path_of(folder, args.id)):
            print(f"{turn.time}\nYOU    {turn.you}\nBRAIN  {turn.brain}\n")
    else:
        ids = list_ids(folder)
        if not ids:
            print(f"no conversations in {folder}")
        for conversation_id in ids:
            print(_history_row(conversation_id, read_turns(path_of(folder, conversation_id))))
    return 0


def _history_row(conversation_id: str, turns: list[Turn]) -> str:
    start = turns[0].time.replace("T", " ") if turns else "-"
    words = turns[0].you.split() if turns else []
    first = " ".join(words[:8]) + (" ..." if len(words) > 8 else "")
    return f"{conversation_id:<18}  {start:<19}  {len(turns):>3} turns  {first}"


def cmd_doctor(args: argparse.Namespace) -> int:
    return run_doctor(_cfg_from_args(args))


def _shared_flags() -> argparse.ArgumentParser:
    env = os.environ.get
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--host", default=env("QWEN_BRAIN_HOST", "127.0.0.1"), help="Address of the model server")
    p.add_argument("--port", type=int, default=int(env("QWEN_BRAIN_PORT", 8080)), help="Port of the model server")
    p.add_argument("--model", default=env("QWEN_BRAIN_MODEL"), help="GGUF file of the chat model")
    p.add_argument("--llama-server", default=env("LLAMA_SERVER"), help="The llama-server program")
    p.add_argument("--stt-host", default=env("QWEN_BRAIN_STT_HOST", "127.0.0.1"), help="Address of the live text")
    p.add_argument("--stt-port", type=int, default=int(env("QWEN_BRAIN_STT_PORT", 18765)), help="Port of the live text")
    p.add_argument("--start-server", action="store_true", help="Start the model server when it is not running")
    p.add_argument(
        "--allow-lan",
        action="store_true",
        help="Allow a non-loopback --host, and send the Hermes key to a non-loopback address",
    )
    p.add_argument("--backend", choices=("llm", "hermes"), default=env("QWEN_BRAIN_BACKEND", "llm"), help="Who answers")
    p.add_argument("--no-eager", action="store_true", help="No hidden drafts: wait for the final sentence")
    p.add_argument("--eager-silence", type=float, help="Seconds of silence before a draft starts")
    p.add_argument("--max-tokens", type=int, help="Length of a casual answer in tokens")
    return p


def _speech_flags() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument(
        "--tts",
        choices=("off", "windows", "http"),
        help="Read replies aloud (default: QWEN_BRAIN_TTS or off)",
    )
    p.add_argument("--tts-voice", help="Voice name, default chosen by the language of the reply")
    p.add_argument("--tts-url", help="Speech server for --tts http (default: QWEN_BRAIN_TTS_URL)")
    return p


def _conversation_flags() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--no-save", action="store_true", help="Do not write the conversation to disk")
    p.add_argument(
        "--resume",
        nargs="?",
        const="newest",
        metavar="ID",
        help="Continue a saved conversation, the newest one without an ID",
    )
    return p


def build_parser() -> argparse.ArgumentParser:
    shared = _shared_flags()
    speech = _speech_flags()
    talk = [shared, speech, _conversation_flags()]
    p = argparse.ArgumentParser(
        prog="qwen_brain",
        description="Talk to a large language model that runs on your own PC.",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("serve", help="Start the model server", parents=[shared])
    s.add_argument("--same-console", action="store_true", help="Run it in this window")
    s.set_defaults(func=cmd_serve)

    m = sub.add_parser("listen", help="Answer what the microphone hears", parents=talk)
    m.set_defaults(func=cmd_listen)

    c = sub.add_parser("chat", help="Type instead of talking", parents=talk)
    c.set_defaults(func=cmd_chat)

    h = sub.add_parser("history", help="List, print or delete saved conversations")
    h.add_argument("id", nargs="?", help="Conversation to print")
    h.add_argument("--delete", action="store_true", help="Remove it")
    h.set_defaults(func=cmd_history)

    d = sub.add_parser("doctor", help="Check what listen needs", parents=[shared, speech])
    d.set_defaults(func=cmd_doctor)
    return p


def main(argv: list[str] | None = None) -> int:
    load_env_file(Path(".env"))
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (LlamaServerError, SpeechError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    except FileNotFoundError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
