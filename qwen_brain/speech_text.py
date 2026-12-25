"""Turn a token stream into pieces that can be read aloud."""

from __future__ import annotations

import re
import unicodedata

_ABBREVIATIONS = frozenset(
    "mr mrs ms dr prof sr jr vs etc e.g i.e no st jl dll dsb dst yg hlm yth sdr bpk rp".split()
)
# A sentence end: CJK punctuation, a line break, or .!? followed by a space.
_END_RE = re.compile(r"[\u3002\uff1f\uff01]|\n|[.!?\u2026]+[\"')\]*_]*(?=\s)")
_CLAUSE_RE = re.compile(r"[,;:](?=\s)|[，、；：]")
_FIRST_WORDS = 4
_FIRST_MAX_WORDS = 14
_MAX_CHARS = 400

_LINK_RE = re.compile(r"\[([^\]]*)\]\([^)]*\)")
_URL_RE = re.compile(r"(?:https?://|www\.)\S*[^\s.,;:!?)\]]")
_LINE_MARK_RE = re.compile(r"(?m)^\s*(?:#{1,6}|>|[-*+•])\s+")
_MARK_RE = re.compile(r"[*_`~|#<>\[\]]+")


def clean_for_speech(text: str) -> str:
    """Drop markdown, emoji and URLs. Empty when nothing is left to say."""
    t = _URL_RE.sub(" ", _LINK_RE.sub(r"\1", text or ""))
    t = _MARK_RE.sub(" ", _LINE_MARK_RE.sub("", t))
    # So: emoji and pictures. Mn and Cf: their invisible modifiers. Sk: skin tones.
    t = "".join(c for c in t if unicodedata.category(c) not in {"So", "Sk", "Cf"} and c != "\ufe0f")
    t = " ".join(t.split())
    return t if any(c.isalnum() for c in t) else ""


def _ends_sentence(piece: str, mark: str) -> bool:
    if not mark.startswith("."):
        return True
    words = piece[: -len(mark)].split()
    if not words:
        return False
    last = words[-1].lower().lstrip("(\"'")
    # An abbreviation, an initial, or the number of a list item.
    if last in _ABBREVIATIONS or (len(last) == 1 and last.isalpha()):
        return False
    return not (len(words) == 1 and last.isdigit())


class SentenceCutter:
    """The first piece comes early, later pieces are whole sentences."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._buf = ""
        self._first = True

    def feed(self, delta: str) -> list[str]:
        self._buf += delta
        pieces = []
        while (end := self._cut_point()) > 0:
            piece, self._buf = self._buf[:end].strip(), self._buf[end:]
            if piece:
                pieces.append(piece)
                self._first = False
        return pieces

    def flush(self) -> list[str]:
        rest = self._buf.strip()
        self.reset()
        return [rest] if rest else []

    def _cut_point(self) -> int:
        buf = self._buf
        for m in _END_RE.finditer(buf):
            if _ends_sentence(buf[: m.end()].strip(), m.group()):
                return m.end()
        if self._first:
            for m in _CLAUSE_RE.finditer(buf):
                head = buf[: m.end()]
                if len(head.split()) >= _FIRST_WORDS or len(head) >= 25:
                    return m.end()
            if len(buf.split()) > _FIRST_MAX_WORDS:
                return buf.rstrip().rfind(" ")
        if len(buf) > _MAX_CHARS:
            return max(buf.rfind(" ", 0, _MAX_CHARS), 0) or _MAX_CHARS
        return 0


_ID_WORDS = frozenset(
    "yang dan aku kamu gue gw lu nggak enggak gak tidak ini itu ada apa iya sih dong deh kok udah sudah "
    "bisa mau jadi kalau kalo sama buat lagi aja saja banget gitu kayak kita dia besok nanti".split()
)
_EN_WORDS = frozenset(
    "the and you i is are was it that this to of a in for on with not do can will what how yes no "
    "have be my your just so but".split()
)


def guess_language(text: str) -> str:
    """Two-letter code of the reply, for picking a voice. Empty when unsure."""
    if re.search(r"[\u3040-\u30ff]", text):
        return "ja"
    if re.search(r"[\uac00-\ud7af]", text):
        return "ko"
    if re.search(r"[\u4e00-\u9fff]", text):
        return "zh"
    words = re.findall(r"[a-z]+", text.lower())
    ind = sum(w in _ID_WORDS for w in words)
    eng = sum(w in _EN_WORDS for w in words)
    if ind and ind >= eng:
        return "id"
    return "en" if eng else ""
