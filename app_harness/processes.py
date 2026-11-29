"""Bounded child processes. Models never supply command strings."""

import os
import json
import subprocess
import sys
from pathlib import Path


def child_environment():
    names = ("PATH", "SYSTEMROOT", "WINDIR", "TEMP", "TMP", "USERPROFILE", "HOME",
             "LOCALAPPDATA", "APPDATA", "DOCKER_HOST", "DOCKER_CONTEXT")
    environment = {key: os.environ[key] for key in names if key in os.environ}
    environment.update(PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1")
    return environment


def execute(command, *, cwd, log_dir, timeout, on_spawn=None, extra_env=None):
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    with (log_dir / "stdout.log").open("wb") as stdout, (log_dir / "stderr.log").open("wb") as stderr:
        environment = child_environment()
        environment.update(extra_env or {})
        process = subprocess.Popen(command, cwd=cwd, env=environment,
                                   stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr,
                                   creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        try:
            if on_spawn:
                on_spawn(process.pid)
            try:
                code = process.wait(timeout=timeout)
                return code, False
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
                return process.returncode, True
        finally:
            # Includes Ctrl+C and exceptions in on_spawn: do not abandon our child.
            if process.poll() is None:
                process.kill()
                process.wait()


def run_worker(job_dir, timeout, on_spawn):
    package_root = Path(__file__).resolve().parent.parent
    request = json.loads((job_dir / "request.json").read_text(encoding="utf-8"))
    # Only the trusted OpenAI client process gets this key. Generated code runs
    # separately in Docker, whose environment and mounts do not contain it.
    credentials = {"OPENAI_API_KEY": os.environ.get("OPENAI_API_KEY", "")} if request["provider"] == "openai" else {}
    return execute([sys.executable, "-B", "-m", "app_harness.worker", str(job_dir)],
                   cwd=package_root, log_dir=job_dir, timeout=timeout, on_spawn=on_spawn, extra_env=credentials)


def read_log(path, limit=10000):
    if not path.exists():
        return ""
    with path.open("rb") as stream:
        stream.seek(0, 2)
        size = stream.tell()
        stream.seek(max(0, size - limit))
        return stream.read(limit).decode("utf-8", errors="replace")

