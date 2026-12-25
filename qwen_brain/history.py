"""Conversations on disk: one JSON Lines file each, one finished turn per line."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional

_ID_RE = re.compile(r"[0-9A-Za-z_-]+")


@dataclass
class Turn:
    time: str
    you: str
    brain: str


def data_dir() -> Path:
    override = os.environ.get("QWEN_BRAIN_DATA")
    if override:
        return Path(override)
    base = os.environ.get("LOCALAPPDATA")
    return Path(base) / "qwen-brain" / "conversations" if base else Path.home() / ".qwen-brain" / "conversations"


def path_of(folder: Path, conversation_id: str) -> Path:
    path = folder / f"{conversation_id}.jsonl"
    if not _ID_RE.fullmatch(conversation_id) or not path.is_file():
        raise FileNotFoundError(f"no conversation {conversation_id!r}. See `python -m qwen_brain history`.")
    return path


def read_turns(path: Path) -> list[Turn]:
    """Finished turns. A damaged line is skipped."""
    turns = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            data = json.loads(line)
            turn = Turn(str(data.get("time") or ""), data["you"], data["brain"])
        except (ValueError, KeyError, TypeError, AttributeError, RecursionError):
            continue
        if isinstance(turn.you, str) and isinstance(turn.brain, str):
            turns.append(turn)
    return turns


def list_ids(folder: Path) -> list[str]:
    return sorted(p.stem for p in folder.glob("*.jsonl") if _ID_RE.fullmatch(p.stem))


def newest_id(folder: Path) -> Optional[str]:
    """The conversation written to last."""
    paths = [folder / f"{name}.jsonl" for name in list_ids(folder)]
    return max(paths, key=lambda p: (p.stat().st_mtime_ns, p.stem)).stem if paths else None


class Conversation:
    """Appends turns to one file. The file appears with the first turn."""

    def __init__(self, folder: Path, conversation_id: str = ""):
        self.folder = folder
        self.id = conversation_id or self._new_id()
        self.path = folder / f"{self.id}.jsonl"

    def _new_id(self) -> str:
        base = datetime.now().strftime("%Y%m%d-%H%M%S")
        name, n = base, 1
        while (self.folder / f"{name}.jsonl").exists():
            n += 1
            name = f"{base}-{n}"
        return name

    def add(self, you: str, brain: str) -> None:
        turn = {"time": datetime.now().isoformat(timespec="seconds"), "you": you, "brain": brain}
        line = (json.dumps(turn, ensure_ascii=False) + "\n").encode("utf-8", errors="replace")
        self.folder.mkdir(parents=True, exist_ok=True)
        with self.path.open("ab+") as f:
            # A line cut off by a crash must not swallow this one.
            if f.tell():
                f.seek(-1, os.SEEK_END)
                if f.read(1) != b"\n":
                    f.write(b"\n")
            f.write(line)
