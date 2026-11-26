import base64
import json
import os
import subprocess
import sys
from pathlib import Path
from threading import Lock


class BlipRuntime:
    def __init__(self):
        root = Path(__file__).resolve().parent
        project = root.parents[1]
        local = project / ".venv-blip" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        self.python = os.environ.get("BLIP_PYTHON") or str(local if local.is_file() else sys.executable)
        self.worker = root / "blip_worker.py"
        self.process = None
        self.lock = Lock()

    def _close(self):
        process, self.process = self.process, None
        if process is None:
            return
        if process.stdin:
            process.stdin.close()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        if process.stdout:
            process.stdout.close()

    def close(self):
        with self.lock:
            self._close()

    def _read(self):
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError("BLIP worker stopped; see server log")
        value = json.loads(line)
        if "error" in value:
            raise RuntimeError(value["error"])
        return value

    def _start(self):
        if self.process is not None and self.process.poll() is None:
            return
        self._close()
        self.process = subprocess.Popen(
            [self.python, "-u", str(self.worker)], stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, stderr=None, text=True, encoding="utf-8",
            bufsize=1, env={**os.environ, "PYTHONIOENCODING": "utf-8"}
        )
        if not self._read().get("ready"):
            raise RuntimeError("BLIP worker initialization failed")

    def caption(self, data):
        with self.lock:
            try:
                self._start()
                message = json.dumps({"image": base64.b64encode(data).decode("ascii")})
                self.process.stdin.write(message + "\n")
                self.process.stdin.flush()
                return self._read()["caption"]
            except Exception:
                self._close()
                raise
