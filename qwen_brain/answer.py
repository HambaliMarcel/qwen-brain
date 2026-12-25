"""What happens to an answer the user can see, in `listen` and `chat` alike."""

from __future__ import annotations

from typing import Callable, Optional

from .history import Conversation
from .tts import TtsSink


class Answer:
    """Speaks the answer as it arrives and saves it once it is finished."""

    def __init__(
        self,
        tts: TtsSink,
        conversation: Optional[Conversation],
        on_error: Callable[[str], None],
    ):
        self.tts = tts
        self.conversation = conversation
        self.on_error = on_error
        self._said = False
        self._quiet = False

    def begin(self) -> None:
        """A new answer: drop whatever is still being spoken."""
        self.stop()
        self._quiet = False

    def say(self, text: str) -> None:
        if text and not self._quiet:
            self._said = True
            self.tts.on_token(text)

    def finish(self, you: str, brain: str) -> None:
        if not self._said:
            self.say(brain)
        self.tts.flush()
        self._said = self._quiet = False
        if self.conversation and you and brain:
            try:
                self.conversation.add(you, brain)
            except OSError as e:
                self.conversation = None
                self.on_error(f"conversation is not saved: {e}")

    def stop(self) -> None:
        """Go quiet now, and stay quiet for the rest of this answer."""
        self.tts.cancel()
        self._said = False
        self._quiet = True
