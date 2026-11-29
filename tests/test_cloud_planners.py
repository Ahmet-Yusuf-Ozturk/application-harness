"""Direct API contracts tested with recorded-shape responses; no network or paid calls."""

import json
import urllib.error

import pytest

from app_harness.cli import main
from app_harness.engine import DEMO
from app_harness.models import Manifest, Plan
from app_harness.processes import child_environment
from app_harness.providers import cloud_plan, planner_schema


@pytest.fixture
def manifest():
    return Manifest.model_validate_json((DEMO / "manifest.json").read_text())


def response(provider, text=None):
    text = text if text is not None else (DEMO / "plan.json").read_text()
    if provider == "openai":
        return {"status": "completed", "output": [{"type": "message", "content": [
            {"type": "output_text", "text": text}]}], "usage": {"output_tokens": 200}}
    return {"stop_reason": "end_turn", "content": [{"type": "text", "text": text}],
            "usage": {"output_tokens": 200}}


@pytest.fixture(params=["openai", "anthropic"])
def provider(request, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "fake-openai-key")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fake-anthropic-key")
    return request.param


def test_provider_auth_payload_and_validation(provider, manifest, monkeypatch):
    calls = []
    def post(url, payload, timeout, headers):
        calls.append((url, payload, timeout, headers))
        return response(provider)
    monkeypatch.setattr("app_harness.providers.post_json", post)
    plan, usage = cloud_plan(provider, manifest, "chosen-model", allow_cloud=True, max_output_tokens=2048)
    assert plan.tasks[0].id == "storage" and usage["output_tokens"] == 200
    assert len(calls) == 1
    url, payload, timeout, headers = calls[0]
    assert timeout == 120 and payload["model"] == "chosen-model"
    if provider == "openai":
        assert url == "https://api.openai.com/v1/responses"
        assert headers == {"Authorization": "Bearer fake-openai-key"}
        assert payload["text"]["format"]["strict"] is True and payload["store"] is False
        assert payload["max_output_tokens"] == 2048
    else:
        assert url == "https://api.anthropic.com/v1/messages"
        assert headers["x-api-key"] == "fake-anthropic-key"
        assert headers["anthropic-version"] == "2023-06-01"
        assert payload["output_config"]["format"]["type"] == "json_schema"
        assert payload["max_tokens"] == 2048
    assert "fake-" not in json.dumps(payload)


def test_no_network_without_opt_in_or_key(provider, manifest, monkeypatch):
    monkeypatch.setattr("app_harness.providers.post_json", lambda *args: pytest.fail("Unexpected network call"))
    with pytest.raises(ValueError, match="allow-cloud"):
        cloud_plan(provider, manifest, "model")
    monkeypatch.delenv("OPENAI_API_KEY")
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    with pytest.raises(ValueError, match="API_KEY"):
        cloud_plan(provider, manifest, "model", allow_cloud=True)


@pytest.mark.parametrize("failure", ["truncated", "refusal", "invalid_json", "out_of_scope", "limit_violation"])
def test_invalid_response_never_becomes_a_plan(provider, manifest, monkeypatch, failure):
    result = response(provider)
    if failure in ("truncated", "refusal"):
        if provider == "anthropic":
            result["stop_reason"] = "max_tokens" if failure == "truncated" else "refusal"
        elif failure == "truncated":
            result["status"] = "incomplete"
        else:
            result["output"][0]["content"] = [{"type": "refusal", "refusal": "Cannot comply"}]
    elif failure == "invalid_json":
        result = response(provider, "not json")
    else:
        raw = json.loads((DEMO / "plan.json").read_text())
        if failure == "out_of_scope":
            raw["tasks"][0]["allowed_paths"] = ["verify.py"]
        else:
            raw["tasks"][0]["max_attempts"] = 99
        result = response(provider, json.dumps(raw))
    monkeypatch.setattr("app_harness.providers.post_json", lambda *args: result)
    with pytest.raises(ValueError):
        cloud_plan(provider, manifest, "model", allow_cloud=True)


def test_http_failure_is_not_retried_or_logged_verbatim(provider, manifest, monkeypatch):
    calls = []
    def fail(*args):
        calls.append(args)
        raise urllib.error.HTTPError("https://example.invalid/secret", 429, "sensitive response", {}, None)
    monkeypatch.setattr("app_harness.providers.post_json", fail)
    with pytest.raises(ValueError, match="HTTP 429") as error:
        cloud_plan(provider, manifest, "model", allow_cloud=True)
    assert len(calls) == 1
    assert "secret" not in str(error.value) and "sensitive" not in str(error.value)


def test_cli_selects_provider_and_saves_valid_plan(provider, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("app_harness.providers.post_json", lambda *args: response(provider))
    output = tmp_path / "plan.json"
    args = ["plan", "--provider", provider, "--model", "chosen-model", "--allow-cloud", "--out", str(output)]
    assert main(args) == 0
    assert Plan.model_validate_json(output.read_text()).tasks[0].id == "storage"
    report = json.loads(capsys.readouterr().out)
    assert report["provider"] == provider and report["usage"]["output_tokens"] == 200
    assert "fake-" not in output.read_text()
    monkeypatch.setattr("app_harness.providers.post_json", lambda *args: pytest.fail("Must not call before checking output"))
    assert main(args) == 1


def test_cloud_keys_are_not_inherited_by_workers(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "fake-openai-key")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fake-anthropic-key")
    assert "OPENAI_API_KEY" not in child_environment()
    assert "ANTHROPIC_API_KEY" not in child_environment()


def test_wire_schema_keeps_original_constraints_local():
    wire = planner_schema()
    task = wire["$defs"]["Task"]
    assert task["additionalProperties"] is False
    assert set(task["required"]) == set(task["properties"])
    assert "maximum" not in task["properties"]["max_attempts"]
    assert '"maximum": 5' in task["properties"]["max_attempts"]["description"]
    assert Plan.model_json_schema()["$defs"]["Task"]["properties"]["max_attempts"]["maximum"] == 5
