from __future__ import annotations

import socket
import threading
import unittest

from qwen_brain.bus import MAX_LINE_BYTES, SttBusClient


class BusTests(unittest.TestCase):
    def serve(self, *payloads: bytes) -> int:
        """Send one payload per connection, then hang up."""
        server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server.bind(("127.0.0.1", 0))
        server.listen(4)
        server.settimeout(5.0)
        self.addCleanup(server.close)

        def run():
            for payload in payloads:
                try:
                    conn, _ = server.accept()
                    with conn:
                        conn.sendall(payload)
                except OSError:
                    return

        threading.Thread(target=run, daemon=True).start()
        return server.getsockname()[1]

    def first_event(self, port: int):
        client = SttBusClient("127.0.0.1", port)
        got = []

        def consume():
            for ev in client.iter_events():
                got.append(ev)
                client.stop()
                return

        t = threading.Thread(target=consume, daemon=True)
        t.start()
        t.join(5.0)
        client.stop()
        self.assertTrue(got, "no event received")
        return got[0]

    def test_roundtrip(self):
        ev = self.first_event(self.serve(b'{"v":1,"type":"commit","text":"tes","utterance_id":9}\n'))
        self.assertEqual((ev.type, ev.text, ev.utterance_id), ("commit", "tes", 9))

    def test_bad_field_types_are_skipped(self):
        bad = (
            b'{"type":"live","utterance_id":"x"}\n'
            b'{"type":"live","silence_sec":[1]}\n'
            b'{"type":"live","utterance_id":Infinity}\n'
            b"[1]\nnot json\n"
        )
        ev = self.first_event(self.serve(bad + b'{"type":"commit","text":"ok"}\n'))
        self.assertEqual(ev.text, "ok")

    def test_endless_line_drops_the_connection(self):
        port = self.serve(b"x" * (MAX_LINE_BYTES + 8192), b'{"type":"commit","text":"ok"}\n')
        self.assertEqual(self.first_event(port).text, "ok")


if __name__ == "__main__":
    unittest.main()
