import argparse
import json
import subprocess
import sys
from pathlib import Path

import pytest

from app_harness.cli import runtime_config
from app_harness.engine import DEMO, Engine, create_run, export_run
from app_harness.files import RunLock, apply_proposal, tree_hash
from app_harness.models import Manifest, Plan, Proposal, safe_relative, validate_plan
from app_harness.processes import execute
from app_harness.providers import ollama_plan, ollama_proposal
from app_harness.store import Store
from app_harness.verifier import verify


def new_run(tmp_path):
    return create_run(tmp_path / "run", DEMO / "manifest.json", DEMO / "plan.json",
                      runtime_config(argparse.Namespace(), demo=True))


@pytest.mark.parametrize("path", ["../secret", "/absolute", "C:/secret", "a\\b", "a/../b", "a//b",
                                      "NUL.txt", "dir./file", "a ", "a:b", "a?b", "a\x01b"])
def test_reject_unsafe_paths(path):
    with pytest.raises(ValueError):
        safe_relative(path)


def test_plan_rejects_cycle_and_out_of_scope():
    manifest = Manifest.model_validate_json((DEMO / "manifest.json").read_text())
    raw = json.loads((DEMO / "plan.json").read_text())
    raw["tasks"][0]["depends_on"] = ["api"]
    with pytest.raises(ValueError):
        Plan.model_validate(raw)
    raw["tasks"][0]["depends_on"] = []
    raw["tasks"][0]["allowed_paths"] = ["verify.py"]
    with pytest.raises(ValueError):
        validate_plan(Plan.model_validate(raw), manifest)


def test_proposal_validates_all_paths_before_writing(tmp_path):
    proposal = Proposal(summary="bad", blocked_reason="", files=[
        {"path": "notes.py", "content": "ok"}, {"path": "verify.py", "content": "bypass"}])
    with pytest.raises(ValueError):
        apply_proposal(tmp_path, proposal, ["notes.py"])
    assert list(tmp_path.iterdir()) == []


def test_recovery_consumes_attempt_without_promoting(tmp_path):
    root = new_run(tmp_path)
    store = Store(root)
    try:
        job, attempt = store.reserve("storage")
        assert attempt == 1
        store.reconcile()
        row = store.tasks()[0]
        assert (row["attempts"], row["status"]) == (1, "needs_repair")
        assert store.get("artifact") is None
        assert store.job(job)["status"] == "interrupted"
        assert store.reserve("storage")[1] == 2
    finally:
        store.close()


def test_second_supervisor_cannot_lock_run(tmp_path):
    with RunLock(tmp_path / ".lock"):
        code = "from pathlib import Path; from app_harness.files import RunLock; RunLock(Path(__import__('sys').argv[1])).__enter__()"
        result = subprocess.run([sys.executable, "-c", code, str(tmp_path / ".lock")], capture_output=True)
        assert result.returncode != 0
        assert b"Another supervisor" in result.stderr


def test_timeout_reaps_worker(tmp_path):
    pids = []
    code, timed_out = execute([sys.executable, "-c", "import time; time.sleep(60)"],
                              cwd=tmp_path, log_dir=tmp_path, timeout=0.2, on_spawn=pids.append)
    assert timed_out and code != 0 and len(pids) == 1


def test_cloud_planner_omits_format_but_validates(monkeypatch):
    manifest = Manifest.model_validate_json((DEMO / "manifest.json").read_text())
    calls = []
    def response(url, payload, timeout):
        calls.append(payload)
        return {"message": {"content": (DEMO / "plan.json").read_text()}}
    monkeypatch.setattr("app_harness.providers.post_json", response)
    with pytest.raises(ValueError):
        ollama_plan(manifest, "kimi-k3:cloud")
    assert calls == []
    plan, usage = ollama_plan(manifest, "kimi-k3:cloud", allow_cloud=True)
    validate_plan(plan, manifest)
    assert "format" not in calls[-1]
    ollama_plan(manifest, "local-model")
    assert "format" in calls[-1]
    monkeypatch.setattr("app_harness.providers.post_json", lambda *args: {"message": {"content": "not JSON"}})
    with pytest.raises(ValueError):
        ollama_plan(manifest, "kimi-k3:cloud", allow_cloud=True)


def test_live_proposals_cannot_use_host_verifier(tmp_path):
    import hashlib
    checks = tmp_path / "checks"
    checks.mkdir()
    script = checks / "verify.py"
    script.write_text("raise RuntimeError('must never execute')")
    with pytest.raises(ValueError):
        verify(tmp_path, checks, ["storage"], mode="fixture", worker_mode="ollama",
               image="unused", timeout=1, log_dir=tmp_path / "logs",
               expected_script_hash=hashlib.sha256(script.read_bytes()).hexdigest())


def test_network_permission_error_is_not_application_failure(monkeypatch, capsys):
    import importlib.util
    import urllib.error
    spec = importlib.util.spec_from_file_location("trusted_checks", DEMO / "verify.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    def denied(*args):
        raise urllib.error.URLError(PermissionError("Socket access denied"))
    monkeypatch.setattr(module, "api_checks", denied)
    monkeypatch.setattr(sys, "argv", ["verify.py", str(DEMO), "api"])
    original_path = list(sys.path)
    try:
        assert module.main() == 1
        report = json.loads(capsys.readouterr().out)
        assert "infrastructure_error" in report and not report["passed"]
    finally:
        sys.path[:] = original_path


def test_attempt_limit_is_retained_on_resume(tmp_path, monkeypatch):
    root = new_run(tmp_path)
    monkeypatch.setattr(Engine, "check", lambda *args: {"outcome": "failed", "detail": "Incorrect behavior"})
    result = Engine(root).run()
    assert result["status"] == "human_review"
    assert result["job_count"] == 3
    assert result["tasks"][0]["attempts"] == 3
    assert result["tasks"][1]["attempts"] == 0
    assert Engine(root).run()["job_count"] == 3


def test_final_regression_failure_prevents_completion(tmp_path, monkeypatch):
    root = new_run(tmp_path)
    monkeypatch.setattr(Engine, "check", lambda self, store, candidate, ids, logs, remaining:
                        {"outcome": "failed" if len(ids) > 1 else "passed"})
    result = Engine(root).run()
    assert all(row["status"] == "accepted" for row in result["tasks"])
    assert result["status"] == "human_review"
    with pytest.raises(ValueError):
        export_run(root, tmp_path / "output")


def test_worker_adapter_rejects_malformed_or_cloud_output(monkeypatch):
    request = {"model": "qwen2.5-coder:3b", "endpoint": "http://127.0.0.1:11434",
               "application_contract": "Notes", "task": {}, "context": {}, "feedback": "",
               "num_ctx": 4096, "num_predict": 2048, "timeout": 2}
    monkeypatch.setattr("app_harness.providers.post_json", lambda *args:
                        {"message": {"content": '{"summary":"done","files":[],"blocked_reason":""}'}})
    with pytest.raises(ValueError):
        ollama_proposal(request)
    request["model"] = "kimi-k3:cloud"
    with pytest.raises(ValueError, match="locally installed"):
        ollama_proposal(request)


def test_verification_error_resumes_without_new_worker(tmp_path, monkeypatch):
    root = new_run(tmp_path)
    real_check = Engine.check
    def check(self, store, candidate, ids, log_dir, remaining):
        if ids == ["api"]:
            return {"outcome": "error", "detail": "Verifier unavailable"}
        return real_check(self, store, candidate, ids, log_dir, remaining)
    monkeypatch.setattr(Engine, "check", check)
    first = Engine(root).run()
    assert first["status"] == "blocked" and first["job_count"] == 3
    assert first["tasks"][1]["status"] == "awaiting_verification"
    # Synthetic verifier isolates recovery mechanics; real HTTP is checked separately.
    monkeypatch.setattr(Engine, "check", lambda *args: {"outcome": "passed"})
    second = Engine(root).run()
    assert second["status"] == "complete" and second["job_count"] == 3
    exported = export_run(root, tmp_path / "output")
    assert (exported / "server.py").exists()
    with pytest.raises(FileExistsError):
        export_run(root, exported)


def test_modified_pending_candidate_is_not_accepted(tmp_path, monkeypatch):
    root = new_run(tmp_path)
    monkeypatch.setattr(Engine, "check", lambda *args: {"outcome": "error", "detail": "offline"})
    assert Engine(root).run()["status"] == "blocked"
    store = Store(root)
    try:
        job = store.tasks()[0]["current_job"]
    finally:
        store.close()
    (root / "jobs" / job / "candidate" / "notes.py").write_text("changed")
    monkeypatch.setattr(Engine, "check", lambda *args: {"outcome": "passed"})
    result = Engine(root).run()
    assert result["status"] == "human_review" and result["artifact"] is None


def test_real_demo_end_to_end(tmp_path):
    """Real child workers, SQLite, loopback HTTP, and final integrated acceptance."""
    root = new_run(tmp_path)
    result = Engine(root).run()
    if result["status"] == "blocked" and "10013" in result["reason"]:
        pytest.skip("Sandbox blocked loopback; rerun with localhost access")
    assert result["status"] == "complete", result
    assert result["job_count"] == 3
    assert [row["attempts"] for row in result["tasks"]] == [2, 1]
    store = Store(root)
    try:
        events = store.events()
        verdicts = [e["payload"]["outcome"] for e in events if e["kind"] == "verification"]
        assert verdicts == ["failed", "passed", "passed"]
        assert len([e for e in events if e["kind"] == "worker_reaped"]) == 3
        assert store.get("elapsed_seconds") > 0
        assert tree_hash(Path(result["artifact"])) == store.job(store.get("artifact"))["artifact_hash"]
    finally:
        store.close()
    repair_request = json.loads(next(p for p in (root / "jobs").glob("*/request.json")
                                     if json.loads(p.read_text())["attempt"] == 2).read_text())
    assert "if True" in repair_request["context"]["notes.py"]
    assert "Search must include all and only" in repair_request["feedback"]
    assert Engine(root).run()["job_count"] == 3
