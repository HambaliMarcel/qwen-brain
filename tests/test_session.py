from __future__ import annotations

import threading
import unittest
from unittest import mock

from qwen_brain.config import BrainConfig
from qwen_brain.events import SttEvent
from qwen_brain.llm import StreamStats
from qwen_brain.session import AssistantSession, HOLD_PAUSE_SEC


class FakeBrain:
    def __init__(self) -> None:
        self.cancelled = 0
        self.remembered: list[tuple[str, str]] = []

    def cancel(self) -> None:
        self.cancelled += 1

    def remember_turn(self, user_text: str, assistant_text: str) -> None:
        self.remembered.append((user_text, assistant_text))


def event(**values) -> SttEvent:
    data = {
        "type": "live",
        "text": "",
        "display": "",
        "utterance_id": 1,
        "speaking": False,
    }
    data.update(values)
    return SttEvent.from_dict(data)


class CanonicalTurnTests(unittest.TestCase):
    def make_session(self) -> AssistantSession:
        return AssistantSession(BrainConfig(), brain=FakeBrain())

    def test_event_only_does_not_submit_a_scene_turn(self):
        session = self.make_session()
        session._on_event(
            event(
                type="sound",
                text="[cough]",
                display="[cough]",
                event="cough",
                non_speech_only=True,
            )
        )
        self.assertEqual(session._job, 0)
        self.assertEqual(session._publish_job, 0)
        self.assertEqual(session.ui.you, "")
        self.assertEqual(session.ui.event_label, "cough")

    def test_event_cooldown_does_not_spam(self):
        session = self.make_session()
        session._on_event(event(type="sound", text="[cough]", event="cough"))
        session._on_event(event(type="sound", text="[cough]", event="cough"))
        self.assertEqual(session._job, 0)

    def test_spoken_turn_still_finalizes_without_waiting_for_a_tag(self):
        session = self.make_session()
        session._on_event(event(type="commit", text="are you listening", utterance_id=2))
        session._flush_held_turn()
        self.assertEqual(session._latest_prompt, "are you listening")
        self.assertEqual(session.ui.you, "are you listening")
        self.assertEqual(session._publish_job, session._job)

    def test_sound_during_speech_does_not_steal_the_turn(self):
        session = self.make_session()
        session._on_event(
            event(
                type="sound",
                text="[crowing]",
                display="[crowing] serangnya berapa?",
                event="crowing",
                speaking=True,
                utterance_id=8,
            )
        )
        self.assertEqual(session._job, 0)
        self.assertEqual(session.ui.event_label, "crowing")

    def test_matching_last_promotes_hidden_speculation(self):
        session = self.make_session()
        session._job = 4
        session._job_uid = 7
        session.policy.sent_uid = 7
        session.policy.sent_text = "hello there friend how are you"
        session._on_event(
            event(type="commit", text="hello there friend how are you", utterance_id=7)
        )
        self.assertEqual(session._job, 4)
        self.assertEqual(session._publish_job, 4)
        self.assertEqual(session.ui.you, "hello there friend how are you")

    def test_regrown_paragraph_only_sends_the_new_tail(self):
        session = self.make_session()
        sent = "I still feel a shock through every bone when I hear an I love you."
        session._on_event(event(type="commit", text=sent, utterance_id=5))
        session._flush_held_turn()
        self.assertEqual(session._latest_prompt, sent)
        session._on_event(
            event(
                type="commit",
                text="I'm not sure. " + sent + " How did I fall in love this time?",
                utterance_id=5,
            )
        )
        session._flush_held_turn()
        self.assertEqual(session._latest_prompt, "I'm not sure. How did I fall in love this time?")

    def test_decoder_loop_never_becomes_a_turn(self):
        session = self.make_session()
        session._on_event(
            event(type="commit", text=" ".join(["black on"] * 60), utterance_id=9)
        )
        session._flush_held_turn()
        self.assertEqual(session._job, 0)
        self.assertEqual(session._latest_prompt, "")

    def test_duplicate_commit_is_not_a_second_turn(self):
        session = self.make_session()
        session._on_event(event(type="commit", text="apa kabar", utterance_id=3))
        session._flush_held_turn()
        first = session._job
        session._on_event(event(type="commit", text="apa kabar", utterance_id=3))
        self.assertEqual(session._job, first)

    def test_short_gap_does_not_finalize_a_draft(self):
        session = self.make_session()
        session._on_event(
            event(
                type="live",
                text="I'm not",
                speaking=False,
                silence_sec=0.08,
                gap_sec=0.08,
                utterance_id=9,
            )
        )
        self.assertEqual(session._job, 0)
        self.assertEqual(session.ui.you, "")

    def test_incomplete_waits_for_a_real_hold(self):
        session = self.make_session()
        session._on_event(
            event(
                type="live",
                text="I'm not",
                speaking=False,
                silence_sec=BrainConfig().eager_silence_sec + 0.02,
                gap_sec=1.0,
                utterance_id=9,
            )
        )
        self.assertEqual(session._job, 0)
        session._on_event(
            event(
                type="live",
                text="I'm not",
                speaking=False,
                silence_sec=HOLD_PAUSE_SEC + 0.02,
                gap_sec=1.0,
                utterance_id=9,
            )
        )
        self.assertEqual(session._job, 0)
        session._flush_held_turn()
        self.assertGreaterEqual(session._job, 1)
        self.assertEqual(session._publish_job, session._job)
        self.assertEqual(session.ui.you, "I'm not")

    def test_complete_sentence_stays_hidden_until_hold(self):
        session = self.make_session()
        session._on_event(
            event(
                type="live",
                text="jam berapa sekarang ya?",
                speaking=False,
                decoding=False,
                silence_sec=BrainConfig().eager_silence_sec + 0.02,
                utterance_id=9,
            )
        )
        self.assertGreaterEqual(session._job, 1)
        self.assertEqual(session._publish_job, 0)
        self.assertEqual(session.ui.you, "")
        session._on_event(
            event(
                type="live",
                text="jam berapa sekarang ya?",
                speaking=False,
                decoding=False,
                silence_sec=HOLD_PAUSE_SEC + 0.02,
                utterance_id=9,
            )
        )
        self.assertEqual(session._publish_job, session._job)
        self.assertEqual(session.ui.you, "jam berapa sekarang ya?")

    def test_language_leak_is_not_a_turn(self):
        session = self.make_session()
        session._on_event(
            event(
                type="live",
                text="language Canton",
                speaking=False,
                silence_sec=HOLD_PAUSE_SEC + 0.05,
                utterance_id=11,
            )
        )
        self.assertEqual(session._job, 0)

    def test_complete_while_speaking_does_not_start(self):
        session = self.make_session()
        session._stable_text = "jam berapa sekarang ya?"
        session._stable_at = 0.0
        session._on_event(
            event(
                type="live",
                text="jam berapa sekarang ya?",
                speaking=True,
                silence_sec=0.0,
                gap_sec=0.0,
                utterance_id=10,
            )
        )
        self.assertEqual(session._job, 0)
        self.assertEqual(session._publish_job, 0)

    def test_short_commits_are_stitched_before_the_brain(self):
        session = self.make_session()
        session._on_event(event(type="commit", text="Every.", utterance_id=20))
        session._on_event(event(type="commit", text="Every day.", utterance_id=21))
        self.assertEqual(session._job, 0)
        session._on_event(event(type="commit", text="To a joy.", utterance_id=22))
        self.assertGreaterEqual(session._job, 1)
        self.assertEqual(session._latest_prompt, "Every day. To a joy.")
        self.assertEqual(session.ui.you, "Every day. To a joy.")

    def test_long_commit_still_fires_immediately(self):
        session = self.make_session()
        session._on_event(
            event(type="commit", text="I can't wait a moment more", utterance_id=30)
        )
        self.assertGreaterEqual(session._job, 1)
        self.assertEqual(session._latest_prompt, "I can't wait a moment more")

    def test_live_growth_does_not_print_a_second_you(self):
        session = self.make_session()
        session._on_event(
            event(
                type="live",
                text="jam berapa sekarang ya?",
                speaking=False,
                decoding=False,
                silence_sec=HOLD_PAUSE_SEC + 0.02,
                utterance_id=12,
            )
        )
        first = session.ui.you
        job = session._job
        session._on_event(
            event(
                type="live",
                text="jam berapa sekarang ya ini",
                speaking=False,
                decoding=False,
                silence_sec=HOLD_PAUSE_SEC + 0.02,
                utterance_id=12,
            )
        )
        self.assertEqual(session.ui.you, first)
        self.assertEqual(session._publish_job, job)


class LiveBrain(FakeBrain):
    def __init__(self, reply=None) -> None:
        super().__init__()
        self.reply = reply

    def ticket(self) -> int:
        return self.cancelled

    def ask(self, prompt, on_token=None, *, remember=True, gen=None):
        if isinstance(self.reply, Exception):
            raise self.reply
        return "ok", StreamStats()


class TurnStateTests(unittest.TestCase):
    def blocked_by_state_lock(self, session, action) -> None:
        done = threading.Event()
        with session._state_lock:
            t = threading.Thread(target=lambda: (action(), done.set()), daemon=True)
            t.start()
            self.assertFalse(done.wait(0.1), "turn state changed without the lock")
        self.assertTrue(done.wait(2.0))

    def test_event_and_watchdog_wait_for_the_lock(self):
        session = AssistantSession(BrainConfig(), brain=FakeBrain())
        self.blocked_by_state_lock(session, lambda: session._on_event(event(type="commit", text="Every.")))
        self.assertEqual(session._held, "Every.")
        self.blocked_by_state_lock(session, lambda: session._tick(session._held_at + 60))
        self.assertEqual(session._latest_prompt, "Every.")

    def test_reset_does_not_rerun_the_old_prompt(self):
        session = AssistantSession(BrainConfig(), brain=FakeBrain())
        session._on_event(event(type="commit", text="I can't wait a moment more"))
        session._reset_stuck("test")
        self.assertEqual(session._done_job, session._job)

    def test_commit_after_a_failed_draft_asks_again(self):
        session = AssistantSession(BrainConfig(), brain=LiveBrain(OSError("down")))
        line = "jam berapa sekarang ya?"
        session._on_event(event(text=line, silence_sec=0.6, utterance_id=9))
        draft = session._job
        session._execute(line, "eager", draft)
        session._on_event(event(type="commit", text=line, utterance_id=9))
        self.assertEqual(session._job, draft + 1)

    def test_failed_reply_is_shown_and_not_remembered(self):
        brain = LiveBrain(OSError("dropped"))
        session = AssistantSession(BrainConfig(), brain=brain)
        session._on_event(event(type="commit", text="I can't wait a moment more"))
        session._execute(session._latest_prompt, "commit", session._job)
        self.assertEqual(session.ui.metrics.errors, 1)
        self.assertEqual(brain.remembered, [])

    def test_one_bad_event_does_not_end_the_listener(self):
        session = AssistantSession(BrainConfig(backend="hermes"), brain=FakeBrain())
        session.ui = mock.MagicMock()
        seen = []

        def handle(ev):
            seen.append(ev.utterance_id)
            if ev.utterance_id == 1:
                raise RuntimeError("boom")

        session._on_event = handle
        with mock.patch("qwen_brain.session.SttBusClient") as client:
            client.return_value.iter_events.return_value = [event(utterance_id=1), event(utterance_id=2)]
            self.assertEqual(session.run(), 0)
        self.assertEqual(seen, [1, 2])
        session.ui.note_error.assert_called_once()


if __name__ == "__main__":
    unittest.main()
