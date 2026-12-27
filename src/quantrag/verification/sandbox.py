from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

RUNNER = Path(__file__).with_name("sandbox_runner.py")
DEFAULT_DATA = {"single": "ou", "portfolio": "pair", None: "none"}


class Sandbox:
    def __init__(self, timeout: float = 120.0, workdir: Path | None = None) -> None:
        self.timeout = timeout
        self.workdir = workdir

    def run(self, code: str, interface: str | None = None, data: str | None = None) -> dict:
        data = data or DEFAULT_DATA.get(interface, "none")
        if self.workdir is not None:
            self.workdir.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile("w", suffix=".py", dir=self.workdir, delete=False, encoding="utf-8") as fh:
            fh.write(code)
            path = Path(fh.name)
        try:
            return self.run_file(path, interface, data)
        finally:
            path.unlink(missing_ok=True)

    def run_file(self, path: Path, interface: str | None, data: str) -> dict:
        command = [sys.executable, "-I", str(RUNNER), str(path), interface or "import", data]
        try:
            completed = subprocess.run(command, capture_output=True, text=True, timeout=self.timeout)
        except subprocess.TimeoutExpired:
            return {"ok": False, "error": f"timed out after {self.timeout:.0f}s"}
        lines = [line for line in completed.stdout.splitlines() if line.startswith("{")]
        if not lines:
            return {"ok": False, "error": (completed.stderr or completed.stdout or "no output")[-1500:]}
        return json.loads(lines[-1])
