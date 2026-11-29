import argparse
import json
import os

import pytest

from app_harness.cli import runtime_config
from app_harness.engine import DEMO, Engine, create_run
from app_harness.environment import load_credentials
from app_harness.reviewer import Review, openai_review
from app_harness.store import Store


def review_result(decision="retry"):
    return Review(decision=decision, diagnosis="Public function is missing",
                  repair_instructions="Expose module-level list_notes(db_path, query=None). Preserve the contract.",
                  human_review_reason="Required dependency is outside allowed files" if decision == "human_review" else "")


def test_unexplained_escalation_is_rejected():
    with pytest.raises(ValueError, match="explicit blocker"):
        Review(decision="human_review", diagnosis="Wrong interface", repair_instructions="Refactor it",
               human_review_reason="")


def new_run(tmp_path):
    config = runtime_config(argparse.Namespace(), demo=True)
    config.update(auto_review=True, review_model="test-review-model")
    return create_run(tmp_path / "run", DEMO / "manifest.json", DEMO / "plan.json", config)


def test_dotenv_loads_only_credentials_without_interpolation_or_overwrite(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "existing")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    file = tmp_path / ".env"
    file.write_text('OPENAI_API_KEY="file-key"\nANTHROPIC_API_KEY="literal-${OPENAI_API_KEY}"\nUNRELATED=ignored\n')
    load_credentials(file)
    assert os.environ["OPENAI_API_KEY"] == "existing"
    assert os.environ["ANTHROPIC_API_KEY"] == "literal-${OPENAI_API_KEY}"
    assert os.environ.get("UNRELATED") != "ignored"


def test_cloud_review_contract(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "fake-secret")
    calls = []
    def post(url, payload, timeout, headers):
        calls.append(payload)
        assert url == "https://api.openai.com/v1/responses"
        assert headers == {"Authorization": "Bearer fake-secret"}
        assert "fake-secret" not in json.dumps(payload)
        return {"status": "completed", "output": [{"type": "message", "content": [
            {"type": "output_text", "text": review_result().model_dump_json()}]}], "usage": {"output_tokens": 50}}
    monkeypatch.setattr("app_harness.reviewer.post_json", post)
    result, usage = openai_review({"current_files": {"notes.py": "class Notes: pass"}}, "test-model", 60)
    assert result.decision == "retry" and usage["output_tokens"] == 50
    assert calls[0]["max_output_tokens"] == 2048
    assert calls[0]["store"] is False


def test_review_adds_two_attempts_only_and_resume_cannot_repeat(tmp_path, monkeypatch):
    root = new_run(tmp_path)
    calls = []
    def review(evidence, model, timeout):
        calls.append(evidence)
        return review_result(), {"output_tokens": 50}
    monkeypatch.setattr("app_harness.engine.openai_review", review)
    monkeypatch.setattr(Engine, "check", lambda *args: {"outcome": "failed", "detail": "Behavior failed"})
    result = Engine(root).run()
    assert result["status"] == "human_review" and result["job_count"] == 5
    assert result["tasks"][0]["attempts"] == 5
    assert len(calls) == 1 and calls[0]["attempts_used"] == 3
    assert result["reviews"][0]["status"] == "completed"
    assert Engine(root).run()["job_count"] == 5 and len(calls) == 1
    requests = [json.loads(path.read_text()) for path in (root / "jobs").glob("*/request.json")]
    assisted = [request for request in requests if request["attempt"] > 3]
    assert len(assisted) == 2
    assert all(request["reviewer_advice"]["decision"] == "retry" for request in assisted)


def test_review_then_repair_accepts_only_after_tests(tmp_path, monkeypatch):
    root = new_run(tmp_path)
    monkeypatch.setattr("app_harness.engine.openai_review", lambda *args: (review_result(), {}))
    def checks(self, store, candidate, ids, logs, remaining):
        storage = store.tasks()[0]
        return {"outcome": "failed" if ids == ["storage"] and storage["attempts"] <= 3 else "passed"}
    monkeypatch.setattr(Engine, "check", checks)
    result = Engine(root).run()
    assert result["status"] == "complete"
    assert result["tasks"][0]["attempts"] == 4
    assert result["tasks"][1]["attempts"] == 1
    store = Store(root)
    try:
        kinds = [event["kind"] for event in store.events()]
        assert kinds.index("review_completed") < kinds.index("task_accepted")
        with pytest.raises(ValueError, match="already settled"):
            store.finish_review(store.reviews()[0]["id"], review_result(), {})
        assert store.get("review_grants") == {"storage": 2}
    finally:
        store.close()


@pytest.mark.parametrize("outcome", ["human_review", "error"])
def test_no_retry_grant_on_escalation_or_api_error(tmp_path, monkeypatch, outcome):
    root = new_run(tmp_path)
    def review(*args):
        if outcome == "error":
            raise ValueError("Provider unavailable")
        return review_result("human_review"), {}
    monkeypatch.setattr("app_harness.engine.openai_review", review)
    monkeypatch.setattr(Engine, "check", lambda *args: {"outcome": "failed"})
    result = Engine(root).run()
    assert result["job_count"] == 3 and result["status"] == "human_review"
    assert Engine(root).run()["job_count"] == 3
    assert len(result["reviews"]) == 1


def test_no_cloud_review_for_verifier_infrastructure_error(tmp_path, monkeypatch):
    root = new_run(tmp_path)
    monkeypatch.setattr("app_harness.engine.openai_review", lambda *args: pytest.fail("No paid diagnosis for unavailable verifier"))
    monkeypatch.setattr(Engine, "check", lambda *args: {"outcome": "error", "detail": "Docker unavailable"})
    result = Engine(root).run()
    assert result["status"] == "blocked" and result["reviews"] == []


def test_interrupted_review_is_not_replayed(tmp_path, monkeypatch):
    root = new_run(tmp_path)
    store = Store(root)
    try:
        review_id = store.reserve_review("storage", {"evidence": "reserved before request"})
        store.reconcile()
        assert store.reviews()[0]["status"] == "error"
        assert store.get("review_grants", {}) == {}
        with pytest.raises(ValueError):
            store.finish_review(review_id, review_result(), {})
    finally:
        store.close()


def test_run_review_budget_is_persisted(tmp_path):
    root = new_run(tmp_path)
    store = Store(root)
    try:
        store.reserve_review("storage", {})
        store.reserve_review("api", {})
        with pytest.raises(ValueError, match="budget"):
            store.reserve_review("third", {})
    finally:
        store.close()
