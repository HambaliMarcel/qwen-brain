"""The brain must not answer its own voice, and must still hear the user."""

from __future__ import annotations

import unittest

from qwen_brain.echo import EchoFilter

REPLY = "Besok cuacanya cerah, jadi kita bisa jalan ke pantai pagi pagi."


class Clock:
    now = 100.0

    def __call__(self) -> float:
        return self.now


class EchoTests(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.echo = EchoFilter(clock=self.clock)

    def speak(self, text: str = REPLY) -> None:
        self.echo.started(text)

    def test_the_spoken_words_are_echo(self):
        self.speak()
        for heard in (
            REPLY,
            "cuacanya cerah jadi kita",
            "besok cuaca nya cerah jadi kita bisa jalan",
            "Besok cuacanya cer",
            "pantai",
        ):
            self.assertIsNone(self.echo.hear(heard, 1), heard)

    def test_nothing_is_echo_while_silent(self):
        self.assertEqual(self.echo.hear(REPLY, 1), REPLY)

    def test_other_words_get_through(self):
        self.speak()
        for heard in ("jam berapa sekarang", "stop", "kenapa"):
            self.assertEqual(self.echo.hear(heard, 1), heard)

    def test_a_lone_stop_gets_through_even_if_the_voice_said_it(self):
        self.speak("Nanti kita stop di situ, tunggu aja.")
        self.assertEqual(self.echo.hear("stop", 1), "stop")
        self.assertEqual(self.echo.hear("tunggu bentar", 2), "tunggu bentar")
        self.assertIsNone(self.echo.hear("kita stop di situ", 3))

    def test_stop_word_after_echoed_words_gets_through(self):
        self.speak()
        self.assertIsNotNone(self.echo.hear("cuacanya cerah jadi kita stop", 1))

    def test_interruption_that_starts_with_echo_loses_only_the_echo(self):
        self.speak()
        self.assertEqual(
            self.echo.hear("cuacanya cerah jadi eh ganti topik dong", 1),
            "eh ganti topik dong",
        )

    def test_short_interruption_after_two_echoed_words_gets_through(self):
        self.speak()
        self.assertIsNotNone(self.echo.hear("cuacanya cerah besok hujan", 1))

    def test_echo_that_arrives_just_after_the_voice_stops(self):
        self.speak()
        self.assertIsNone(self.echo.hear("besok cuacanya", 1))
        self.echo.stopped()
        self.clock.now += 3.0
        self.assertIsNone(self.echo.hear(REPLY, 1))

    def test_an_answer_that_starts_later_may_repeat_the_words(self):
        self.speak("Mau kopi atau teh?")
        self.echo.stopped()
        self.clock.now += 2.0
        self.assertEqual(self.echo.hear("teh", 7), "teh")

    def test_old_words_are_forgotten(self):
        self.speak()
        self.assertIsNone(self.echo.hear("pantai", 1))
        self.echo.stopped()
        self.clock.now += 30.0
        self.assertEqual(self.echo.hear("pantai", 1), "pantai")

    def test_cut_echo_stays_cut_when_the_final_line_comes_late(self):
        self.speak()
        line = "cuacanya cerah jadi eh ganti topik dong"
        self.echo.hear(line, 1)
        self.echo.stopped()
        self.clock.now += 30.0
        self.assertEqual(self.echo.hear(line + " sekarang", 1), "eh ganti topik dong sekarang")


if __name__ == "__main__":
    unittest.main()
