"""Trusted check runner. Live generated applications execute only in Docker."""

import hashlib
import json
import re
import shutil
import subprocess
import sys
import uuid

from .processes import execute, read_log


def verify(candidate, checks_dir, check_ids, *, mode, worker_mode, image,
           timeout, log_dir, expected_script_hash):
    script = checks_dir / "verify.py"
    if hashlib.sha256(script.read_bytes()).hexdigest() != expected_script_hash:
        return {"outcome": "error", "detail": "Protected verification script changed"}
    container = None
    if mode == "fixture":
        if worker_mode != "replay":
            raise ValueError("Host execution is restricted to the known offline fixture")
        command = [sys.executable, "-I", "-B", str(script), str(candidate), *check_ids]
    elif mode == "docker":
        if not shutil.which("docker"):
            return {"outcome": "error", "detail": "Docker is required to verify live generated code"}
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9./:_@-]*", image):
            raise ValueError("Invalid Docker image reference")
        container = "harness-check-" + uuid.uuid4().hex[:12]
        command = ["docker", "run", "--rm", "--pull=never", "--name", container,
                   "--network", "none", "--read-only", "--cap-drop", "ALL",
                   "--security-opt", "no-new-privileges", "--pids-limit", "64",
                   "--memory", "512m", "--cpus", "1", "--user", "65534:65534",
                   "--tmpfs", "/tmp:rw,nosuid,nodev,size=64m",
                   "--mount", f"type=bind,src={candidate},dst=/work,readonly",
                   "--mount", f"type=bind,src={checks_dir},dst=/checks,readonly",
                   image, "python", "-I", "-B", "/checks/verify.py", "/work", *check_ids]
    else:
        raise ValueError("Unknown verifier")
    try:
        code, timed_out = execute(command, cwd=candidate, log_dir=log_dir, timeout=timeout)
        stdout = read_log(log_dir / "stdout.log")
        stderr = read_log(log_dir / "stderr.log")
        if timed_out:
            return {"outcome": "error", "detail": "Verification timed out; no verdict", "stderr": stderr}
        # The verifier emits one final JSON record, independent of worker claims.
        try:
            record = json.loads(stdout.strip().splitlines()[-1])
        except (ValueError, IndexError):
            return {"outcome": "error", "detail": "Verifier produced no valid report", "exit_code": code, "stderr": stderr}
        if record.get("check_ids") != check_ids or type(record.get("passed")) is not bool:
            return {"outcome": "error", "detail": "Verifier report does not match requested checks"}
        if record.get("infrastructure_error"):
            return {"outcome": "error", "detail": record["infrastructure_error"], "report": record}
        return {"outcome": "passed" if code == 0 and record["passed"] else "failed",
                "exit_code": code, "report": record, "stderr": stderr}
    except OSError as error:
        return {"outcome": "error", "detail": str(error)}
    finally:
        if container:
            # Killing the Docker client alone does not stop a running container.
            try:
                subprocess.run(["docker", "rm", "-f", container], capture_output=True,
                               timeout=10, creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0)
            except (OSError, subprocess.TimeoutExpired):
                pass
