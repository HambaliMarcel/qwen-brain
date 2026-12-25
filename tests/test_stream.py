"""SSE handling against a tiny local HTTP server that sends split chunks."""

from __future__ import annotations

import json
import socket
import threading
import unittest

from qwen_brain.config import BrainConfig
from qwen_brain.hermes import HermesBrain
from qwen_brain.llm import LlamaBrain, split_think_stream
from qwen_brain.server import LlamaServerError


def data(obj) -> bytes:
    return b"data: " + json.dumps(obj).encode() + b"\n\n"


def token(text: str) -> bytes:
    return data({"choices": [{"delta": {"content": text}}]})


DONE = b"data: [DONE]\n\n"
HOLD = object()  # pause until the test releases the server


class FakeServer:
    def __init__(self, script, *, chunked: bool = True):
        self.script = script
        self.chunked = chunked
        self.release = threading.Event()
        self.client_gone = threading.Event()
        self.request = b""
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen(1)
        self.sock.settimeout(5.0)
        self.url = f"http://127.0.0.1:{self.sock.getsockname()[1]}"
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        try:
            conn, _ = self.sock.accept()
        except OSError:
            return
        with conn:
            conn.settimeout(5.0)
            while b"\r\n\r\n" not in self.request:
                self.request += conn.recv(65536)
            head, body = self.request.split(b"\r\n\r\n", 1)
            length = int(head.lower().split(b"content-length:")[1].split(b"\r\n")[0])
            while len(body) < length:
                body += conn.recv(65536)
            framing = b"Transfer-Encoding: chunked" if self.chunked else b"Connection: close"
            conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n" + framing + b"\r\n\r\n")
            for part in self.script:
                if part is HOLD:
                    self.release.wait(5.0)
                    continue
                if part is None:  # drop the connection without finishing
                    return
                # Split every event in the middle of its line.
                for piece in (part[:7], part[7:]):
                    if piece:
                        if self.chunked:
                            piece = b"%x\r\n%s\r\n" % (len(piece), piece)
                        try:
                            conn.sendall(piece)
                        except OSError:  # the client cancelled
                            self.client_gone.set()
                            return
            try:
                if self.chunked:
                    conn.sendall(b"0\r\n\r\n")
                conn.shutdown(socket.SHUT_WR)
                if not conn.recv(1):
                    self.client_gone.set()
            except OSError:
                self.client_gone.set()

    def close(self):
        self.release.set()
        self.sock.close()
        self.thread.join(5.0)


class StreamTests(unittest.TestCase):
    def brain(self, script, **kwargs) -> tuple[LlamaBrain, FakeServer]:
        server = FakeServer(script, **kwargs)
        self.addCleanup(server.close)
        brain = LlamaBrain(BrainConfig())
        brain.base_url = server.url
        return brain, server

    def test_normal_stream(self):
        finish = data({"choices": [{"delta": {}, "finish_reason": "stop"}]})
        brain, _ = self.brain([token("Halo "), token("kamu"), finish, DONE])
        text, stats = brain.ask("hai")
        self.assertEqual(text, "Halo kamu")
        self.assertFalse(stats.cancelled)
        self.assertEqual([t.role for t in brain.history], ["user", "assistant"])

    def test_token_arrives_before_the_next_one_is_sent(self):
        brain, server = self.brain([token("a"), HOLD, DONE])
        first = threading.Event()
        worker = threading.Thread(target=lambda: brain.ask("hai", on_token=lambda d, s: first.set()))
        worker.start()
        prompt = first.wait(2.0)
        server.release.set()
        worker.join(5.0)
        self.assertTrue(prompt, "token was held back until more bytes arrived")

    def test_connection_dropped_after_first_token_is_an_error(self):
        for chunked in (True, False):
            brain, _ = self.brain([token("Separuh"), None], chunked=chunked)
            with self.assertRaises(LlamaServerError):
                brain.ask("cerita")
            self.assertEqual(brain.history, [])

    def test_error_event_is_an_error(self):
        brain, _ = self.brain([token("Separuh"), data({"error": {"message": "slot failed"}}), DONE])
        with self.assertRaisesRegex(LlamaServerError, "slot failed"):
            brain.ask("cerita")
        self.assertEqual(brain.history, [])

    def test_cancel_unblocks_the_read_and_closes_the_connection(self):
        brain, server = self.brain([token("a"), HOLD])
        first = threading.Event()
        result = []
        worker = threading.Thread(
            target=lambda: result.append(brain.ask("hai", on_token=lambda d, s: first.set())),
            daemon=True,
        )
        worker.start()
        self.assertTrue(first.wait(2.0))
        brain.cancel()
        worker.join(2.0)
        self.assertFalse(worker.is_alive(), "ask() still blocked after cancel()")
        self.assertTrue(result[0][1].cancelled)
        self.assertEqual(brain.history, [])
        server.release.set()
        self.assertTrue(server.client_gone.wait(2.0))

    def test_cancel_reaches_every_open_stream(self):
        brain, server = self.brain([token("a"), HOLD])
        other = FakeServer([token("b"), HOLD])
        self.addCleanup(other.close)
        gen = brain.ticket()
        streams = []
        for url in (server.url, other.url):
            brain.base_url = url
            stream = brain._stream([], gen)
            next(stream)
            streams.append(stream)
        brain.cancel()
        for stream in streams:
            worker = threading.Thread(target=list, args=(stream,), daemon=True)
            worker.start()
            worker.join(2.0)
            self.assertFalse(worker.is_alive())

    def test_cancel_before_the_request_sends_nothing(self):
        brain, server = self.brain([token("a"), DONE])
        ticket = brain.ticket()
        brain.cancel()
        text, stats = brain.ask("hai", gen=ticket)
        self.assertEqual((text, stats.cancelled, server.request), ("", True, b""))

    def test_split_think_tag_is_not_shown(self):
        brain, _ = self.brain([token("<thi"), token("nk>secret</think>Halo <3"), token(" <"), DONE])
        shown = []
        text, _ = brain.ask("hai", on_token=lambda d, s: shown.append(d))
        self.assertEqual("".join(shown), "Halo <3 <")
        self.assertEqual(text, "Halo <3 <")
        self.assertEqual(split_think_stream("a </thi"), ("</thi", "a "))


class HermesKeyTests(unittest.TestCase):
    def sent_request(self, **values) -> bytes:
        server = FakeServer([token("ok"), DONE])
        self.addCleanup(server.close)
        brain = HermesBrain(BrainConfig(hermes_api=server.url, hermes_api_key="k-test", **values))
        self.assertEqual(brain.ask("hai")[0], "ok")
        return server.request.lower()

    def test_loopback_gets_the_key(self):
        self.assertIn(b"authorization: bearer k-test", self.sent_request())

    def test_other_hosts_do_not_get_the_key(self):
        from unittest import mock

        with mock.patch("qwen_brain.hermes.is_loopback", return_value=False):
            self.assertNotIn(b"authorization", self.sent_request())
            self.assertIn(b"authorization", self.sent_request(allow_lan=True))


if __name__ == "__main__":
    unittest.main()
