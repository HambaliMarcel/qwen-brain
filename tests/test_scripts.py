"""The process filter and cmd quoting used by the PowerShell scripts."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HELPER = Path(__file__).resolve().parents[1] / "scripts" / "stack-process.ps1"
POWERSHELL = shutil.which("powershell") if os.name == "nt" else None
ASR = "Qwen3-ASR-1.7B-Q4_K_M.gguf"


def powershell(script: str, payload) -> list:
    """Run `script` with the helper loaded and $in bound to the payload."""
    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp) / "in.json"
        source.write_text(json.dumps(payload), encoding="ascii")
        command = f". '{HELPER}'; $in = Get-Content -Raw '{source}' | ConvertFrom-Json; {script}"
        done = subprocess.run(
            [POWERSHELL, "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", command],
            capture_output=True,
            text=True,
            timeout=40,
            check=True,
        )
    return done.stdout.splitlines()


@unittest.skipUnless(POWERSHELL, "needs Windows PowerShell")
class ProcessFilterTests(unittest.TestCase):
    def test_only_this_stack_is_identified(self):
        cases = [
            ("llama-server.exe", rf"C:\x\llama-server.exe -m C:\m\{ASR} --port 9999", "llama-server"),
            ("llama-server.exe", rf'"C:\x y\llama-server.exe" -m "C:\m n\{ASR}" --port 9999', "llama-server"),
            ("llama-server.exe", r"C:\x\llama-server.exe -m C:\m\other.gguf --port 8080", ""),
            ("llama-server.exe", rf"C:\x\llama-server.exe -m C:\m\{ASR} --port 8081", ""),
            ("node.exe", "node server.js --port 8080", ""),
            ("python.exe", "python -m qwen3_asr_stream.integrator --bus-port 18765", "integrator"),
            ("python.exe", "python -m qwen_brain listen --port 8080", "brain"),
            ("python.exe", "python -m http.server 8080", ""),
            ("python.exe", "python notes.py qwen_brain listen", ""),
            ("cmd.exe", r'cmd.exe /k title Qwen ASR bus && python -m x', "window"),
            ("cmd.exe", "cmd.exe /k title my server", ""),
        ]
        got = powershell(
            "foreach ($c in $in) { $k = Get-StackProcessKind -Name $c[0] -CommandLine $c[1] "
            f"-ServerPorts @(9999, 8080) -ModelNames @('{ASR}'); \"=$k\" }}",
            [[name, line] for name, line, _ in cases],
        )
        self.assertEqual(got, [f"={kind}" for _, _, kind in cases])

    def test_cmd_quoting_keeps_arguments_unchanged(self):
        args = ['say "hi"', "%PATH%", "a&b", "C:\\dir with space\\", "x^y!", "(1|2)<3>", "plain"]
        quoted = powershell("foreach ($a in $in) { ConvertTo-CmdArg $a }", args)
        echo = "import json,sys;print(json.dumps(sys.argv[1:]))"
        program = f'"{sys.executable}"'
        line = f'cmd /d /c ver >nul && {program} -c "{echo}" {" ".join(quoted)}'
        done = subprocess.run(line, capture_output=True, text=True, timeout=20, check=True)
        self.assertEqual(json.loads(done.stdout), args)

    def test_flag_is_found_in_both_spellings(self):
        got = powershell(
            "foreach ($f in $in) { Test-Flag @($f) '--hop' }",
            ["--hop", "--hop=0.6", "--hop-x", "--max-tokens"],
        )
        self.assertEqual(got, ["True", "True", "False", "False"])

    def test_settings_file_does_not_replace_the_environment(self):
        lines = ["# LLAMA_SERVER=no", "QB_A = one two ", 'QB_B="C:\\x y\\m.gguf"', "QB_C=file", "QB_D="]
        got = powershell(
            "$env:QB_C = 'set'; $f = Join-Path $env:TEMP ('qb-' + $PID + '.env'); "
            "Set-Content -LiteralPath $f -Value $in -Encoding UTF8; Import-EnvFile $f; Remove-Item $f; "
            "foreach ($n in 'QB_A', 'QB_B', 'QB_C', 'QB_D') { '=' + [Environment]::GetEnvironmentVariable($n) }",
            lines,
        )
        self.assertEqual(got, ["=one two", "=C:\\x y\\m.gguf", "=set", "="])


if __name__ == "__main__":
    unittest.main()
