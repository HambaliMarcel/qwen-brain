"""Tell the brain's own voice, picked up by the microphone, from the user."""

from __future__ import annotations

import re
import threading
from difflib import SequenceMatcher, get_close_matches
from time import monotonic
from typing import Callable, Optional

# A line that starts this soon after the voice stops can still be the voice.
GRACE_SEC = 1.0
# The final line of an echo arrives this long after the voice stops, at most.
TAIL_SEC = 6.0
# A new word from this list is an interruption, however much echo surrounds it.
_STOP_WORDS = frozenset(
    "stop wait hold pause hey tunggu bentar sebentar berhenti diam cukup udah woi hei".split()
)
# Chinese, Japanese and Korean have no spaces: one character is one word.
_WORD_RE = re.compile(
    r"[\u3040-\u30ff\u4e00-\u9fff\uac00-\ud7af]|[^\W_\u3040-\u30ff\u4e00-\u9fff\uac00-\ud7af]+(?:'[^\W_]+)*"
)


def _words(text: str) -> list[str]:
    return [w.lower().replace("'", "") for w in _WORD_RE.findall(text)]


def _matches(spoken: list[str], heard: list[str]) -> list[bool]:
    """Which heard words follow the spoken ones, allowing small mishearings."""
    vocab = set(spoken)
    near = [w if w in vocab else next(iter(get_close_matches(w, vocab, 1, 0.75)), w) for w in heard]
    found = [False] * len(heard)
    for block in SequenceMatcher(None, spoken, near, autojunk=False).get_matching_blocks():
        # One common word on its own proves little in a longer line.
        if block.size >= 2 or len(heard) <= 2:
            found[block.b : block.b + block.size] = [True] * block.size
    # A live draft can end in the middle of a word.
    if found and len(heard[-1]) >= 2 and any(w.startswith(heard[-1]) for w in vocab):
        found[-1] = True
    return found


def _is_echo(heard: list[str], found: list[bool]) -> bool:
    if all(word in _STOP_WORDS for word in heard):
        return False  # "stop" alone wins, even if the voice just said it
    run = longest = 0
    for word, ok in zip(heard, found):
        if not ok and word in _STOP_WORDS:
            return False
        run = 0 if ok else run + 1
        longest = max(longest, run)
    return longest < 3 and sum(found) >= 0.6 * len(found)


def _drop_words(text: str, count: int) -> str:
    ends = [m.end() for m in _WORD_RE.finditer(text)]
    if count > len(ends):
        return ""
    return text[ends[count - 1] :].lstrip(" ,.;:!?-")


class EchoFilter:
    def __init__(self, clock: Callable[[], float] = monotonic):
        self._clock = clock
        self._lock = threading.Lock()
        self._spoken: list[str] = []
        self._playing = False
        self._ended = float("-inf")
        # Utterances that began while the voice could be heard.
        self._uids: set[int] = set()
        # Utterances that began with echo: how many words to leave out.
        self._cut: dict[int, int] = {}

    def started(self, text: str) -> None:
        with self._lock:
            if not self._playing and self._clock() - self._ended > TAIL_SEC:
                self._spoken.clear()
                self._uids.clear()
            self._spoken = (self._spoken + _words(text))[-400:]
            self._playing = True

    def stopped(self) -> None:
        with self._lock:
            if self._playing:
                self._playing = False
                self._ended = self._clock()

    def audible(self) -> bool:
        with self._lock:
            return self._playing or self._clock() - self._ended <= GRACE_SEC

    def hear(self, text: str, uid: int) -> Optional[str]:
        """The user's part of an ASR line, or None when it is only echo."""
        with self._lock:
            if uid in self._cut:
                return _drop_words(text, self._cut[uid]) or None
            since = 0.0 if self._playing else self._clock() - self._ended
            if since <= GRACE_SEC:
                self._uids.add(uid)
            elif since > TAIL_SEC or uid not in self._uids:
                return text
            heard = _words(text)
            if not heard:
                return text
            found = _matches(self._spoken, heard)
            if _is_echo(heard, found):
                return None
            lead = found.index(False) if False in found else 0
            if lead < 3:
                return text
            # Count in raw words so the cut holds for later, longer drafts.
            self._cut = {**dict(list(self._cut.items())[-8:]), uid: lead}
            return _drop_words(text, lead) or None
