from __future__ import annotations

import io
import unittest
from contextlib import redirect_stdout

from qwen_brain.ui import BrainUI


def started_ui() -> BrainUI:
    ui = BrainUI()
    ui._started = True  # print rows without banner(), which resizes the console
    return ui


class LogRowTests(unittest.TestCase):
    def printed(self, *rows) -> str:
        ui = started_ui()
        out = io.StringIO()
        with redirect_stdout(out):
            for label, body in rows:
                ui._append_log(label, body, "")
        return out.getvalue()

    def test_duplicate_you_is_ignored(self):
        out = self.printed(("YOU", "apa kabar"), ("YOU", "apa kabar"))
        self.assertEqual(out.count("apa kabar"), 1)

    def test_same_line_in_a_new_turn_is_printed_again(self):
        out = self.printed(("YOU", "iya"), ("BRAIN", "oke"), ("YOU", "iya"), ("BRAIN", "oke"))
        self.assertEqual(out.count("iya"), 2)
        self.assertEqual(out.count("oke"), 2)

    def test_stream_starts_fresh_brain(self):
        from qwen_brain.llm import StreamStats

        ui = BrainUI()
        ui.brain = "old answer"
        stats = StreamStats()
        ui.on_stream("Halo", stats)
        self.assertEqual(ui.brain, "Halo")
        ui.on_stream(" kamu", stats)
        self.assertEqual(ui.brain, "Halo kamu")


if __name__ == "__main__":
    unittest.main()
