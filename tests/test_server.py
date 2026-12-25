from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from qwen_brain.config import DEFAULT_LLAMA, BrainConfig, load_env_file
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

    def test_settings_file_does_not_replace_the_environment(self):
        path = self.exe.with_name(".env")
        path.write_text(
            '\ufeff# QB_A=no\nQB_A = one two \nQB_B="C:\\x y\\m.gguf"\nQB_C=file\nQB_D=\nnonsense\n', encoding="utf-8"
        )
        with mock.patch.dict(os.environ, {"QB_C": "set"}, clear=True):
            load_env_file(path)
            load_env_file(path.with_name("missing"))
            self.assertEqual(dict(os.environ), {"QB_A": "one two", "QB_B": "C:\\x y\\m.gguf", "QB_C": "set"})

    def test_relative_paths_become_absolute(self):
        # The server starts in the folder of llama-server, not in this one.
        folder = os.getcwd()
        self.addCleanup(os.chdir, folder)
        os.chdir(self.model.parent)
        cmd = build_server_cmd(BrainConfig(llama_server=Path(self.exe.name), model=Path(self.model.name)))
        self.assertTrue(Path(cmd[0]).is_absolute())
        self.assertTrue(Path(cmd[cmd.index("-m") + 1]).is_absolute())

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

    def test_missing_files_name_the_variable_to_set(self):
        self.exe.unlink()
        with self.assertRaisesRegex(FileNotFoundError, "LLAMA_SERVER"):
            build_server_cmd(self.cfg())
        self.exe.touch()
        self.model.unlink()
        with self.assertRaisesRegex(FileNotFoundError, "QWEN_BRAIN_MODEL"):
            build_server_cmd(self.cfg())

    def test_llama_server_on_path_is_used_when_the_variable_is_unset(self):
        with mock.patch.dict("os.environ", {}, clear=True):
            with mock.patch("shutil.which", return_value=str(self.exe)):
                self.assertEqual(BrainConfig.from_env().llama_server, self.exe)
            with mock.patch("shutil.which", return_value=None):
                self.assertEqual(BrainConfig.from_env().llama_server, DEFAULT_LLAMA)


if __name__ == "__main__":
    unittest.main()
