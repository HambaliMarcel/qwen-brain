"""Saved conversations, the history command, resume and doctor."""

from __future__ import annotations

import io
import os
import socket
import tempfile
import threading
import unittest
from contextlib import redirect_stderr, redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

from qwen_brain.answer import Answer
from qwen_brain.cli import main
from qwen_brain.config import BrainConfig
from qwen_brain.doctor import run_doctor
from qwen_brain.history import Conversation, list_ids, newest_id, read_turns
from qwen_brain.llm import LlamaBrain, StreamStats
from qwen_brain.session import AssistantSession
from qwen_brain.tts import NullTts
from tests.test_session import FakeBrain, event


class TempFolder(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        env = mock.patch.dict("os.environ", {"QWEN_BRAIN_DATA": tmp.name, "QWEN_BRAIN_TTS": "off"})
        env.start()
        self.addCleanup(env.stop)

    def run_cli(self, *args: str) -> tuple[int, str]:
        out = io.StringIO()
        with redirect_stdout(out), redirect_stderr(out):
            code = main(list(args))
        return code, out.getvalue()


class ConversationTests(TempFolder):
    def test_turns_are_appended_and_a_damaged_line_is_skipped(self):
        c = Conversation(self.folder)
        self.assertFalse(c.path.exists())
        c.add("halo", "hai juga")
        with c.path.open("ab") as f:
            f.write(b'[1]\n{"you": 1, "brain": 2}\n\xff{broken')
        c.add("apa kabar", "baik")
        self.assertEqual([t.you for t in read_turns(c.path)], ["halo", "apa kabar"])

    def test_two_conversations_in_one_second_get_their_own_files(self):
        first = Conversation(self.folder)
        first.add("a", "b")
        second = Conversation(self.folder)
        self.assertNotEqual(first.id, second.id)

    def test_newest_is_the_one_written_last(self):
        for name, stamp in (("b", 100), ("a", 200)):
            Conversation(self.folder, name).add("x", "y")
            os.utime(self.folder / f"{name}.jsonl", (stamp, stamp))
        self.assertEqual(newest_id(self.folder), "a")
        self.assertIsNone(newest_id(self.folder / "missing"))

    def test_history_lists_prints_and_deletes(self):
        Conversation(self.folder, "20260101-090000").add("halo apa kabar", "baik")
        code, out = self.run_cli("history")
        self.assertEqual(code, 0)
        self.assertIn("20260101-090000", out)
        self.assertIn("1 turns  halo apa kabar", out)
        self.assertIn("BRAIN  baik", self.run_cli("history", "20260101-090000")[1])
        self.assertEqual(self.run_cli("history", "20260101-090000", "--delete")[0], 0)
        self.assertEqual(list_ids(self.folder), [])
        self.assertEqual(self.run_cli("history", "20260101-090000")[0], 1)

    def test_history_cannot_leave_its_folder(self):
        outside = self.folder / "outside.jsonl"
        outside.write_text("keep")
        with mock.patch.dict("os.environ", {"QWEN_BRAIN_DATA": str(self.folder / "inner")}):
            self.assertEqual(self.run_cli("history", "../outside", "--delete")[0], 1)
        self.assertTrue(outside.exists())

    def test_resume_puts_the_last_turns_that_fit_back(self):
        brain = LlamaBrain(BrainConfig())
        brain.load_turns([(f"u{i}", f"a{i}") for i in range(9)])
        self.assertEqual([t.content for t in brain.history[:2]], ["u4", "a4"])
        self.assertEqual(len(brain.history), 10)
        brain.load_turns([("x" * 9000, "y"), ("short", "reply")])
        self.assertEqual([t.content for t in brain.history], ["short", "reply"])

    def chat(self, *flags: str, lines=("halo", "")):
        seen = []

        def ask(brain, text, on_token=None, **kwargs):
            seen.append([t.content for t in brain.history])
            on_token("oke", StreamStats())
            return "oke", StreamStats()

        with mock.patch.object(LlamaBrain, "ask", ask), mock.patch("builtins.input", side_effect=lines), mock.patch(
            "qwen_brain.cli.enable_windows_vt"
        ):
            code, out = self.run_cli("chat", *flags)
        return code, out, seen

    def test_chat_saves_and_resumes(self):
        code, out, _ = self.chat()
        self.assertEqual(code, 0)
        self.assertIn("saved to", out)
        first = newest_id(self.folder)
        code, out, seen = self.chat("--resume")
        self.assertIn(f"resumed {first}", out)
        self.assertEqual(seen, [["halo", "oke"]])
        self.assertEqual(list_ids(self.folder), [first])
        self.assertEqual(len(read_turns(self.folder / f"{first}.jsonl")), 2)

    def test_no_save_writes_nothing(self):
        self.assertIn("not saved", self.chat("--no-save")[1])
        self.assertEqual(list_ids(self.folder), [])

    def test_unknown_resume_id_is_an_error(self):
        self.assertEqual(self.chat("--resume", "nope")[0], 1)

    def test_listen_saves_only_finished_visible_turns(self):
        class Brain(FakeBrain):
            def ticket(self):
                return 0

            def ask(self, prompt, on_token=None, **kwargs):
                return "oke", StreamStats()

        c = Conversation(self.folder)
        s = AssistantSession(BrainConfig(), brain=Brain(), conversation=c)
        s._on_event(event(text="jam berapa sekarang ya?", silence_sec=0.6))
        s._execute(s._turn)
        self.assertFalse(c.path.exists())
        s._on_event(event(type="commit", text="jam berapa sekarang ya?"))
        self.assertEqual([(t.you, t.brain) for t in read_turns(c.path)], [("jam berapa sekarang ya?", "oke")])

    def test_a_folder_that_cannot_be_written_does_not_stop_the_talk(self):
        blocker = self.folder / "file"
        blocker.write_text("")
        errors: list[str] = []
        answer = Answer(NullTts(), Conversation(blocker / "sub"), errors.append)
        answer.finish("a", "b")
        answer.finish("c", "d")
        self.assertEqual(len(errors), 1)


class Health(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def log_message(self, *args):
        pass


class DoctorTests(TempFolder):
    def doctor(self, cfg: BrainConfig) -> tuple[int, str]:
        out = io.StringIO()
        with redirect_stdout(out):
            code = run_doctor(cfg)
        return code, out.getvalue()

    def test_all_ok_when_server_and_bus_answer(self):
        server = ThreadingHTTPServer(("127.0.0.1", 0), Health)
        threading.Thread(target=server.serve_forever, args=(0.02,), daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        bus = socket.create_server(("127.0.0.1", 0))
        self.addCleanup(bus.close)
        cfg = BrainConfig(
            port=server.server_address[1],
            stt_port=bus.getsockname()[1],
            llama_server=self.folder / "none.exe",
            model=self.folder / "none.gguf",
        )
        code, out = self.doctor(cfg)
        self.assertEqual(code, 0, out)
        self.assertIn("speech (off): OK", out)
        self.assertIn("only needed to start the server", out)

    def test_missing_things_say_what_to_set(self):
        cfg = BrainConfig(
            port=1,
            stt_port=1,
            llama_server=self.folder / "none.exe",
            model=self.folder / "none.gguf",
            backend="hermes",
            hermes_api="http://127.0.0.1:1",
            tts="http",
        )
        with mock.patch("qwen_brain.doctor.health", return_value=False), mock.patch(
            "qwen_brain.doctor._answers", return_value=False
        ):
            code, out = self.doctor(cfg)
        self.assertEqual(code, 1)
        for word in ("LLAMA_SERVER", "QWEN_BRAIN_MODEL", "serve", "integrator", "HERMES_API", "HERMES_API_KEY", "--tts-url"):
            self.assertIn(word, out)


if __name__ == "__main__":
    unittest.main()
