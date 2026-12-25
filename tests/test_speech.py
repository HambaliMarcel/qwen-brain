"""Sentence cutting, the speech engines and the speaker. No sound, no real voice."""

from __future__ import annotations

import base64
import io
import json
import struct
import sys
import threading
import unittest
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from qwen_brain.config import BrainConfig
from qwen_brain.echo import EchoFilter
from qwen_brain.speech_text import SentenceCutter, clean_for_speech, guess_language
from qwen_brain.tts import HttpVoice, NullTts, Speaker, SpeechError, WindowsVoice, make_tts, wav_seconds


def wav(seconds: float = 0.01) -> bytes:
    out = io.BytesIO()
    with wave.open(out, "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(8000)
        f.writeframes(b"\0\0" * int(8000 * seconds))
    return out.getvalue()


def pieces(text: str, step: int = 3) -> list[str]:
    cutter = SentenceCutter()
    out = []
    for i in range(0, len(text), step):
        out += cutter.feed(text[i : i + step])
    return out + cutter.flush()


class CutterTests(unittest.TestCase):
    def test_first_piece_is_early_and_later_pieces_are_sentences(self):
        self.assertEqual(
            pieces("Kalau menurut gue sih, mending besok aja, soalnya hujan. Terus, kita makan dulu."),
            ["Kalau menurut gue sih,", "mending besok aja, soalnya hujan.", "Terus, kita makan dulu."],
        )

    def test_first_sentence_does_not_wait_for_the_end(self):
        cutter = SentenceCutter()
        self.assertEqual(cutter.feed("Oke. Lanjut"), ["Oke."])

    def test_no_split_inside_numbers_abbreviations_or_lists(self):
        for text in (
            "Harganya 3.5 juta.",
            "Tanya Dr. Budi soal itu.",
            "Bawa buah, e.g. apel.",
            "1. Buka aplikasinya.",
            "Versi 2.0 sudah keluar.",
        ):
            self.assertEqual(pieces(text, 1), [text], text)

    def test_long_text_without_punctuation_is_still_spoken_early(self):
        first = SentenceCutter().feed("satu " * 30)
        self.assertTrue(first)

    def test_markdown_emoji_and_links_are_not_read(self):
        self.assertEqual(
            clean_for_speech("## **Cek** [di sini](https://example.com/a) atau www.example.com \U0001f44d\U0001f3fd."),
            "Cek di sini atau .",
        )
        self.assertEqual(clean_for_speech("- `kode` ini"), "kode ini")
        self.assertEqual(clean_for_speech("\U0001f389 ---"), "")

    def test_reply_language(self):
        self.assertEqual(guess_language("Iya, gue bisa besok."), "id")
        self.assertEqual(guess_language("Sure, that is fine."), "en")
        self.assertEqual(guess_language("はい、そうです"), "ja")
        self.assertEqual(guess_language("Hmm."), "")


class FakeEngine:
    def __init__(self, fail: bool = False):
        self.fail = fail
        self.made: list[tuple[str, str]] = []
        self.hold = threading.Event()
        self.hold.set()
        self.closed = False

    def start(self):
        pass

    def synth(self, text, lang):
        self.hold.wait(5.0)
        if self.fail:
            raise SpeechError("broken")
        self.made.append((text, lang))
        return wav(self.seconds)

    seconds = 0.01

    def close(self):
        self.closed = True


class FakePlayer:
    def __init__(self):
        self.played = 0
        self.stopped = 0
        self.started = threading.Event()

    def play(self, data):
        self.played += 1
        self.started.set()

    def stop(self):
        self.stopped += 1

    def close(self):
        pass


class SpeakerTests(unittest.TestCase):
    def speaker(self, engine):
        self.errors: list[str] = []
        self.player = FakePlayer()
        self.echo = EchoFilter()
        speaker = Speaker(engine, self.echo, self.errors.append, player=self.player)
        self.addCleanup(speaker.close)
        return speaker

    def test_reply_is_spoken_in_pieces_with_one_voice(self):
        engine = FakeEngine()
        s = self.speaker(engine)
        s.on_token("Iya, gue bisa besok pagi. Oke.")
        s.flush()
        self.assertTrue(s.wait(3.0))
        self.assertEqual(engine.made, [("Iya, gue bisa besok pagi.", "id"), ("Oke.", "id")])
        self.assertEqual(self.player.played, 2)
        self.assertIsNone(self.echo.hear("iya gue bisa besok", 1))

    def test_cancel_stops_the_sound_at_once(self):
        engine = FakeEngine()
        engine.seconds = 30.0
        s = self.speaker(engine)
        s.on_token("Satu. Dua. Tiga. ")
        self.assertTrue(self.player.started.wait(3.0))
        s.cancel()
        self.assertEqual(self.player.stopped, 1)
        self.assertTrue(s.wait(3.0))
        self.assertEqual(self.player.played, 1)

    def test_sound_made_before_a_cancel_is_never_played(self):
        engine = FakeEngine()
        engine.hold.clear()
        s = self.speaker(engine)
        s.on_token("Satu. ")
        s.cancel()
        engine.hold.set()
        self.assertTrue(s.wait(3.0))
        self.assertEqual(self.player.played, 0)

    def test_broken_engine_is_reported_once(self):
        s = self.speaker(FakeEngine(fail=True))
        s.on_token("Satu. Dua. ")
        s.flush()
        self.assertTrue(s.wait(3.0))
        self.assertEqual(self.errors, ["no speech: broken"])
        self.assertEqual(self.player.played, 0)

    def test_off_is_the_default(self):
        self.assertIsInstance(make_tts(BrainConfig(), EchoFilter(), print), NullTts)


class WavTests(unittest.TestCase):
    def test_length_survives_a_header_that_overstates_the_size(self):
        data = wav(0.5)
        self.assertAlmostEqual(wav_seconds(data), 0.5)
        at = data.index(b"data") + 4
        endless = data[:at] + struct.pack("<I", 0xFFFFFFFF) + data[at + 4 :]
        self.assertAlmostEqual(wav_seconds(endless), 0.5)

    def test_other_answers_are_refused(self):
        with self.assertRaises(SpeechError):
            wav_seconds(b'{"error": "no"}')


# Stands in for the PowerShell helper: same lines in, same lines out.
HELPER = """
import base64, json, sys
for line in sys.stdin:
    text = json.loads(line)["text"]
    print("ERR no voice" if text == "bad" else base64.b64encode(text.encode()).decode(), flush=True)
"""


class WindowsHelperTests(unittest.TestCase):
    def test_one_helper_serves_every_sentence_and_ends_on_close(self):
        voice = WindowsVoice(command=[sys.executable, "-c", HELPER])
        self.addCleanup(voice.close)
        self.assertEqual(voice.synth("halo é", "id"), "halo é".encode())
        first = voice._proc.pid
        with self.assertRaisesRegex(SpeechError, "no voice"):
            voice.synth("bad", "")
        self.assertEqual(voice.synth("lagi", ""), b"lagi")
        self.assertEqual(voice._proc.pid, first)
        voice.close()
        self.assertIsNotNone(voice._proc.poll())
        with self.assertRaises(SpeechError):
            voice.synth("telat", "")


class HttpVoiceTests(unittest.TestCase):
    def serve(self):
        seen = self.seen = []

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                seen.append(body)
                data = wav()
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, args=(0.02,), daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return f"http://127.0.0.1:{server.server_address[1]}"

    def test_openai_path_gets_the_openai_body(self):
        url = self.serve()
        self.assertEqual(HttpVoice(url + "/v1/audio/speech", "nova").synth("halo", "id"), wav())
        self.assertEqual(
            self.seen[0], {"model": "tts-1", "input": "halo", "voice": "nova", "response_format": "wav"}
        )

    def test_other_paths_get_the_text_only(self):
        HttpVoice(self.serve() + "/say").synth("halo", "id")
        self.assertEqual(self.seen, [{"text": "halo"}])

    def test_other_hosts_need_allow_lan(self):
        with self.assertRaises(SpeechError):
            HttpVoice("http://192.0.2.10/say")
        HttpVoice("http://192.0.2.10/say", allow_lan=True)
        with self.assertRaises(SpeechError):
            HttpVoice("")


if __name__ == "__main__":
    unittest.main()
