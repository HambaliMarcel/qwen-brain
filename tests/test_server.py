from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from qwen_brain.config import BrainConfig
from qwen_brain.server import LlamaServerError, build_server_cmd


class ServerCmdTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.exe = Path(tmp.name) / "llama-server.exe"
        self.model = Path(tmp.name) / "brain.gguf"
        self.exe.touch()
        self.model.touch()

    def cfg(self, **values) -> BrainConfig:
        return BrainConfig(llama_server=self.exe, model=self.model, **values)

    def test_default_speed_flags(self):
        cfg = self.cfg()
        cmd = build_server_cmd(cfg)
        self.assertEqual(cfg.ctx, 3072)
        self.assertFalse(cfg.fit)
        self.assertIn("-c", cmd)
        self.assertEqual(cmd[cmd.index("-c") + 1], "3072")
        self.assertIn("-ub", cmd)
        self.assertEqual(cmd[cmd.index("-ub") + 1], "128")
        self.assertIn("-b", cmd)
        self.assertEqual(cmd[cmd.index("-b") + 1], "256")
        self.assertIn("--reasoning", cmd)
        self.assertEqual(cmd[cmd.index("--reasoning") + 1], "off")
        self.assertEqual(cmd[cmd.index("-ngl") + 1], "99")
        self.assertNotIn("--fit", cmd)
        self.assertIn("draft-mtp", cmd)
        self.assertIn("q4_0", cmd)

    def test_fit_only_when_enabled(self):
        cmd = build_server_cmd(self.cfg(fit=True, ctx_locked=False))
        self.assertIn("--fit", cmd)
        self.assertNotIn("-c", cmd)
        self.assertNotIn("-ngl", cmd)

    def test_lan_host_is_refused_without_opt_in(self):
        for host in ("0.0.0.0", "192.0.2.10", "::"):
            with self.assertRaises(LlamaServerError):
                build_server_cmd(self.cfg(host=host))

    def test_loopback_and_opted_in_hosts_are_accepted(self):
        for host in ("127.0.0.1", "localhost", "::1"):
            cmd = build_server_cmd(self.cfg(host=host))
            self.assertEqual(cmd[cmd.index("--host") + 1], host)
        cmd = build_server_cmd(self.cfg(host="0.0.0.0", allow_lan=True))
        self.assertEqual(cmd[cmd.index("--host") + 1], "0.0.0.0")
        self.assertEqual(self.cfg(host="0.0.0.0").url, "http://127.0.0.1:8080")


if __name__ == "__main__":
    unittest.main()
