import argparse
import json
import urllib.error
from pathlib import Path

import pytest

from app_harness.cli import runtime_config
from app_harness.engine import DEMO, Engine, create_run
from app_harness.files import atomic_json
from app_harness.ladder import CodingLadder, coding_payload, reservation_usd
from app_harness.models import Proposal
from app_harness.processes import run_worker
from app_harness.providers import ProviderUnavailable, openai_proposal
from app_harness.store import Store


def ladder():
    return CodingLadder.model_validate_json((Path(__file__).parent.parent / "config/coding-ladder.json").read_text())


def make_run(tmp_path):
    config = runtime_config(argparse.Namespace())
    return create_run(tmp_path / "run", DEMO / "manifest.json", DEMO / "plan.json", config)


def fake_worker(calls, provider_error=False, scope_error=False):
    def worker(directory, timeout, on_spawn):
        request = json.loads((directory / "request.json").read_text())
        calls.append(request)
        on_spawn(12345)
        if provider_error and request["provider"] == "openai":
            atomic_json(directory / "error.json", {"type": "ProviderUnavailable", "message": "HTTP 429"})
            return 1, False
        files = [{"path": path, "content": (DEMO / "solutions" / path).read_text() +
                  "\n# Coder: " + request["model"] + "\n"} for path in request["task"]["allowed_paths"]]
        if scope_error and request["provider"] == "openai":
            files.append({"path": "verify.py", "content": "pass"})
        atomic_json(directory / "response.json", {
            "proposal": {"summary": "Implemented", "files": files, "blocked_reason": ""},
            "usage": {"input_tokens": 100, "output_tokens": 100}})
        return 0, False
    return worker


def test_cloud_coders_submit_code_and_next_task_returns_to_qwen(tmp_path, monkeypatch):
    root, calls = make_run(tmp_path), []
    monkeypatch.setattr("app_harness.engine.run_worker", fake_worker(calls))
    def check(self, store, candidate, ids, logs, remaining):
        if ids == ["storage"]:
            assert "def list_notes(" in (candidate / "notes.py").read_text()
            return {"outcome": "passed" if "# Coder: gpt-6-astra" in (candidate / "notes.py").read_text() else "failed"}
        return {"outcome": "passed"}
    monkeypatch.setattr(Engine, "check", check)
    result = Engine(root).run(coding_ladder=ladder())
    assert result["status"] == "complete", result
    assert [call["model"] for call in calls] == ["qwen2.5-coder:3b"] * 3 + ["gpt-4.1", "gpt-6-astra", "qwen2.5-coder:3b"]
    assert result["tasks"][0]["attempts"] == 5 and result["tasks"][1]["attempts"] == 1
    assert result["coding_ladder"]["cloud_calls"] == 2
    assert result["coding_ladder"]["reserved_usd"] > 0
    assert "# Coder: gpt-4.1" in calls[4]["context"]["notes.py"]
    assert "# Coder: gpt-6-astra" in calls[5]["context"]["notes.py"]
    assert len(calls[4]["previous_attempts"]) == 4
    assert Engine(root).run()["job_count"] == 6
    assert len(calls) == 6


def test_exhausted_ladder_does_not_repeat_paid_calls_on_resume(tmp_path, monkeypatch):
    root, calls = make_run(tmp_path), []
    monkeypatch.setattr("app_harness.engine.run_worker", fake_worker(calls))
    monkeypatch.setattr(Engine, "check", lambda *args: {"outcome": "failed"})
    first = Engine(root).run(coding_ladder=ladder())
    assert first["status"] == "human_review" and first["job_count"] == 5
    assert Engine(root).run(coding_ladder=ladder())["job_count"] == 5
    assert len(calls) == 5
    changed = ladder().model_copy(update={"max_cloud_calls": 10})
    refused = Engine(root).run(coding_ladder=changed)
    assert "immutable" in refused["reason"] and refused["coding_ladder"]["cloud_calls"] == 2


def test_provider_failure_does_not_escalate_to_more_expensive_model(tmp_path, monkeypatch):
    root, calls = make_run(tmp_path), []
    monkeypatch.setattr("app_harness.engine.run_worker", fake_worker(calls, provider_error=True))
    monkeypatch.setattr(Engine, "check", lambda *args: {"outcome": "failed"})
    result = Engine(root).run(coding_ladder=ladder())
    assert result["status"] == "blocked"
    assert result["tasks"][0]["status"] == "provider_error"
    assert len(calls) == 4 and calls[-1]["model"] == "gpt-4.1"
    assert Engine(root).run()["job_count"] == 4 and len(calls) == 4


def test_unavailable_verifier_stays_on_same_cloud_candidate(tmp_path, monkeypatch):
    root, calls = make_run(tmp_path), []
    monkeypatch.setattr("app_harness.engine.run_worker", fake_worker(calls))
    def check(self, store, *args):
        return {"outcome": "error" if store.coding_tier("storage") else "failed"}
    monkeypatch.setattr(Engine, "check", check)
    assert Engine(root).run(coding_ladder=ladder())["status"] == "blocked"
    assert len(calls) == 4
    monkeypatch.setattr(Engine, "check", lambda *args: {"outcome": "passed"})
    assert Engine(root).run()["status"] == "complete"
    assert len(calls) == 5 and calls[-1]["provider"] == "ollama"


def test_cloud_cannot_modify_protected_checks(tmp_path, monkeypatch):
    root, calls = make_run(tmp_path), []
    protected = (root / "checks/verify.py").read_bytes()
    monkeypatch.setattr("app_harness.engine.run_worker", fake_worker(calls, scope_error=True))
    monkeypatch.setattr(Engine, "check", lambda *args: {"outcome": "failed"})
    result = Engine(root).run(coding_ladder=ladder())
    assert result["status"] == "human_review" and result["artifact"] is None
    assert "cannot write verify.py" in result["tasks"][0]["feedback"]
    assert (root / "checks/verify.py").read_bytes() == protected


@pytest.mark.parametrize("budget", ["calls", "money"])
def test_cloud_budget_stops_before_dispatch(tmp_path, monkeypatch, budget):
    root, calls = make_run(tmp_path), []
    config = ladder()
    if budget == "calls":
        config.max_cloud_calls = 1
    else:
        config.max_reserved_usd = 0.001
    monkeypatch.setattr("app_harness.engine.run_worker", fake_worker(calls))
    monkeypatch.setattr(Engine, "check", lambda *args: {"outcome": "failed"})
    result = Engine(root).run(coding_ladder=config)
    assert "budget exhausted" in result["reason"]
    assert len(calls) == (4 if budget == "calls" else 3)
    assert result["job_count"] == len(calls)
    assert Engine(root).run()["job_count"] == len(calls)


def test_interrupted_cloud_job_keeps_reservation_without_replay(tmp_path):
    root = make_run(tmp_path)
    store = Store(root)
    try:
        store.enable_ladder(ladder())
        store.advance_tier("storage")
        store.reserve("storage", cloud={"tier": 1, "model": "gpt-4.1", "reserved_usd": 0.1})
        store.reconcile()
        assert store.tasks()[0]["status"] == "provider_error"
        assert store.summary()["coding_ladder"]["reserved_usd"] == 0.1
        assert store.tasks()[0]["attempts"] == 1
    finally:
        store.close()


def request_for(model="gpt-6-astra"):
    return {"model": model, "num_predict": 8192, "reasoning_effort": "medium",
            "application_contract": "Notes", "task": {"allowed_paths": ["notes.py"]},
            "context": {"notes.py": "class Notes: pass"}, "feedback": "Module function missing",
            "previous_attempts": [], "timeout": 30}


def test_cloud_coder_api_contract_and_astra_effort(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-only-secret")
    proposal = Proposal(summary="Implemented", files=[{"path": "notes.py", "content": "def list_notes(db_path, query=None): return []"}], blocked_reason="")
    def post(url, payload, timeout, headers):
        assert headers == {"Authorization": "Bearer test-only-secret"}
        assert "test-only-secret" not in json.dumps(payload)
        assert payload["model"] == "gpt-6-astra"
        assert payload["reasoning"] == {"effort": "medium"}
        assert "IMPLEMENT" in payload["instructions"]
        assert payload["text"]["format"]["schema"]["properties"]["files"]
        return {"status": "completed", "output": [{"type": "message", "content": [
            {"type": "output_text", "text": proposal.model_dump_json()}]}], "usage": {"output_tokens": 100}}
    monkeypatch.setattr("app_harness.providers.post_json", post)
    actual, usage = openai_proposal(request_for())
    assert actual == proposal and usage["output_tokens"] == 100
    assert reservation_usd(request_for(), ladder().tiers[1]) > 0


@pytest.mark.parametrize("outcome", ["incomplete", "refusal", "unauthorized"])
def test_cloud_coder_rejects_no_verdict_and_no_silent_retry(monkeypatch, outcome):
    monkeypatch.setenv("OPENAI_API_KEY", "fake-secret")
    calls = []
    def post(*args):
        calls.append(args)
        if outcome == "unauthorized":
            raise urllib.error.HTTPError("https://api.openai.com/v1/responses", 401, "ignored", {}, None)
        if outcome == "incomplete":
            return {"status": "incomplete", "usage": {}}
        return {"status": "completed", "output": [{"type": "message", "content": [{"type": "refusal"}]}]}
    monkeypatch.setattr("app_harness.providers.post_json", post)
    with pytest.raises(ValueError):
        openai_proposal(request_for())
    assert len(calls) == 1


def test_only_trusted_cloud_client_receives_api_key(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "fake-secret")
    captured = []
    monkeypatch.setattr("app_harness.processes.execute", lambda *args, **kwargs: captured.append(kwargs) or (0, False))
    atomic_json(tmp_path / "request.json", {"provider": "ollama"})
    run_worker(tmp_path, 10, lambda pid: None)
    atomic_json(tmp_path / "request.json", {"provider": "openai"})
    run_worker(tmp_path, 10, lambda pid: None)
    assert captured[0]["extra_env"] == {}
    assert captured[1]["extra_env"] == {"OPENAI_API_KEY": "fake-secret"}
    assert "fake-secret" not in (tmp_path / "request.json").read_text()
