"""What the live session says out loud, and when it goes quiet."""

from __future__ import annotations

import unittest

from qwen_brain.config import BrainConfig
from qwen_brain.llm import StreamStats
from qwen_brain.session import AssistantSession, HOLD_PAUSE_SEC
from tests.test_session import FakeBrain, event

LINE = "jam berapa sekarang ya?"


class FakeTts:
    def __init__(self):
        self.text = ""
        self.cancels = 0
        self.flushes = 0
        self.playing = False

    def on_token(self, token):
        self.text += token
        self.playing = True

    def flush(self):
        self.flushes += 1

    def cancel(self):
        self.cancels += 1
        self.text = ""
        self.playing = False

    def busy(self):
        return self.playing


class StepBrain(FakeBrain):
    """Streams 'satu ' and 'dua', running `between` in the middle."""

    between = None

    def ticket(self):
        return 0

    def ask(self, prompt, on_token=None, *, remember=True, gen=None):
        on_token("satu ", StreamStats())
        if self.between:
            self.between()
        on_token("dua", StreamStats())
        return "satu dua", StreamStats()


class VoiceTurnTests(unittest.TestCase):
    def setUp(self):
        self.tts = FakeTts()
        self.brain = StepBrain()
        self.s = AssistantSession(BrainConfig(), brain=self.brain, tts=self.tts)

    def draft(self):
        self.s._on_event(event(text=LINE, silence_sec=0.6, utterance_id=9))

    def final(self):
        self.s._on_event(event(type="commit", text=LINE, utterance_id=9))

    def run_job(self):
        self.s._execute(self.s._turn)

    def say(self, **values):
        self.s._on_event(event(**values))

    def answered_and_speaking(self):
        self.say(type="commit", text="I can't wait a moment more", utterance_id=1)
        self.run_job()
        self.s.echo.started("satu dua tiga empat lima enam")

    def test_hidden_draft_makes_no_sound(self):
        self.draft()
        self.run_job()
        self.assertEqual(self.tts.text, "")
        self.assertEqual(self.tts.flushes, 0)

    def test_finished_draft_is_spoken_once_when_promoted(self):
        self.draft()
        self.run_job()
        self.final()
        self.assertEqual(self.tts.text, "satu dua")
        self.assertEqual(self.tts.flushes, 1)

    def test_draft_promoted_mid_stream_is_spoken_from_the_start(self):
        self.draft()
        self.brain.between = self.final
        self.run_job()
        self.assertEqual(self.tts.text, "satu dua")
        self.assertEqual(self.tts.flushes, 1)

    def test_visible_answer_is_spoken_once(self):
        self.say(type="commit", text="I can't wait a moment more")
        self.run_job()
        self.assertEqual(self.tts.text, "satu dua")

    def test_dropped_draft_is_never_spoken(self):
        self.draft()
        self.run_job()
        self.say(type="commit", text="buka notepad dong sekarang ya", utterance_id=10)
        self.assertEqual(self.tts.text, "")
        self.run_job()
        self.assertEqual(self.tts.text, "satu dua")

    def test_speaking_over_the_answer_stops_it(self):
        self.answered_and_speaking()
        before = self.tts.cancels
        self.say(text="tunggu dulu", speaking=True, utterance_id=2)
        self.assertGreater(self.tts.cancels, before)
        self.assertEqual(self.s.ui.metrics.barge_ins, 1)

    def test_speaking_while_the_answer_streams_aborts_the_turn(self):
        self.brain.between = lambda: self.say(text="eh bentar", speaking=True, utterance_id=2)
        self.say(type="commit", text="I can't wait a moment more", utterance_id=1)
        self.run_job()
        self.assertEqual(self.tts.text, "")
        self.assertEqual(self.brain.remembered, [])

    def test_own_voice_neither_interrupts_nor_starts_a_turn(self):
        self.answered_and_speaking()
        turn, before = self.s._turn, self.tts.cancels
        self.say(text="", speaking=True, utterance_id=2)
        self.say(text="satu dua tiga", speaking=True, utterance_id=2)
        self.say(text="satu dua tiga empat lima", silence_sec=HOLD_PAUSE_SEC + 0.1, utterance_id=2)
        self.say(type="commit", text="satu dua tiga empat lima enam", utterance_id=2)
        self.assertIs(self.s._turn, turn)
        self.assertEqual(self.s._held, "")
        self.assertEqual(self.tts.cancels, before)

    def test_own_voice_does_not_abort_a_reply_still_streaming(self):
        def hear_myself():
            self.s.echo.started("satu")
            self.say(text="", speaking=True, utterance_id=2)
            self.say(text="satu", speaking=True, utterance_id=2)

        self.brain.between = hear_myself
        self.say(type="commit", text="I can't wait a moment more", utterance_id=1)
        self.run_job()
        self.assertEqual(self.tts.text, "satu dua")

    def test_interruption_after_echoed_words_starts_a_turn(self):
        self.answered_and_speaking()
        line = "satu dua tiga eh ganti topik soal makan siang"
        self.say(type="commit", text=line, utterance_id=2)
        self.assertEqual(self.s._turn.prompt, "eh ganti topik soal makan siang")

    def test_the_rest_of_the_answered_line_does_not_stop_the_voice(self):
        self.answered_and_speaking()
        before = self.tts.cancels
        self.say(text="I can't wait a moment more", speaking=True, utterance_id=1)
        self.assertEqual(self.tts.cancels, before)

    def test_once_talked_over_the_rest_of_the_answer_stays_silent(self):
        line = "I can't wait a moment more"
        self.brain.between = lambda: self.say(text=line + " and another thing", speaking=True, utterance_id=1)
        self.say(type="commit", text=line, utterance_id=1)
        self.run_job()
        self.assertEqual(self.tts.text, "")
        self.assertEqual(self.tts.flushes, 1)

    def test_failed_reply_goes_quiet(self):
        def fail():
            raise OSError("dropped")

        self.brain.between = fail
        self.say(type="commit", text="I can't wait a moment more")
        self.run_job()
        self.assertEqual(self.tts.text, "")


if __name__ == "__main__":
    unittest.main()
