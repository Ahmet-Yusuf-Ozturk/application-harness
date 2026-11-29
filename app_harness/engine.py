"""Sequential DAG scheduler, process supervision, and durable acceptance gate."""

import hashlib
import json
import shutil
import time
from pathlib import Path

from .files import RunLock, apply_proposal, atomic_json, scoped_path, tree_hash
from .models import Manifest, Plan, Proposal, Task, validate_plan
from .ladder import CodingLadder, reservation_usd
from .processes import read_log, run_worker
from .store import Store
from .reviewer import openai_review
from .verifier import verify

DEMO = Path(__file__).parent / "demo"


def create_run(root, manifest_path, plan_path, config):
    root, manifest_path = Path(root).resolve(), Path(manifest_path).resolve()
    manifest = Manifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
    plan = Plan.model_validate_json(Path(plan_path).read_text(encoding="utf-8"))
    validate_plan(plan, manifest)
    script = scoped_path(manifest_path.parent, manifest.verifier_script)
    if config["worker"] not in ("replay", "ollama") or config["verifier"] not in ("fixture", "docker"):
        raise ValueError("Unknown runtime mode")
    if config["worker"] == "replay":
        # Host verification is available ONLY for these exact trusted fixtures.
        if manifest_path != (DEMO / "manifest.json").resolve() or plan != Plan.model_validate_json((DEMO / "plan.json").read_text()):
            raise ValueError("Replay is restricted to the bundled demo")
    elif config["verifier"] != "docker":
        raise ValueError("Live model proposals require Docker verification")
    if root.exists():
        raise ValueError("Run directory already exists; choose a new one or use resume")
    root.mkdir(parents=True)
    with RunLock(root / ".lock"):
        (root / "checks").mkdir()
        shutil.copyfile(script, root / "checks" / "verify.py")
        store = Store(root)
        try:
            store.initialize(manifest, plan, config, hashlib.sha256(script.read_bytes()).hexdigest())
            atomic_json(root / "manifest.json", manifest.model_dump())
            atomic_json(root / "plan.json", plan.model_dump())
        finally:
            store.close()
    return root


class Engine:
    def __init__(self, root):
        self.root = Path(root).resolve()
        if not (self.root / "state.sqlite3").is_file():
            raise ValueError("No initialized run at this path")

    def artifact(self, store):
        job_id = store.get("artifact")
        if not job_id:
            return None
        path = self.root / "jobs" / job_id / "candidate"
        if tree_hash(path) != store.job(job_id)["artifact_hash"]:
            raise ValueError("Accepted artifact changed on disk; refusing to reuse it")
        return path

    def retry_or_review(self, store, row, feedback):
        task = Task.model_validate_json(row["spec"])
        fresh = next(t for t in store.tasks() if t["id"] == task.id)
        status = "needs_repair" if store.has_attempt_capacity(task.id, task.model_dump(), fresh["attempts"]) else "human_review"
        store.task_status(task.id, status, feedback[:12000])

    def review_exhausted(self, store, rows, remaining):
        config = store.get("config")
        reviews = store.reviews()
        if not config.get("auto_review") or len(reviews) >= 2:
            return False
        manifest = Manifest.model_validate(store.get("manifest"))
        if len(store.jobs()) >= manifest.max_jobs:
            return False
        reviewed_tasks = {review["task_id"] for review in reviews}
        for row in rows:
            if store.coding_tier(row["id"]) > 0:
                continue
            if row["status"] != "human_review" or row["id"] in reviewed_tasks or not row["current_job"]:
                continue
            job = store.job(row["current_job"])
            if not job["report"] or json.loads(job["report"])["outcome"] != "failed":
                continue
            task = Task.model_validate_json(row["spec"])
            if row["attempts"] < store.attempt_limit(task.id, task.model_dump()):
                continue
            candidate = self.root / "jobs" / job["id"] / "candidate"
            if tree_hash(candidate) != job["artifact_hash"]:
                raise ValueError("Review candidate changed on disk")
            files = {}
            for relative in manifest.allowed_paths:
                path = scoped_path(candidate, relative)
                if path.is_file():
                    files[relative] = path.read_text(encoding="utf-8")
            evidence = {"application_contract": manifest.goal, "task": task.model_dump(),
                        "current_files": files, "verification": json.loads(job["report"]),
                        "attempts_used": row["attempts"]}
            if len(json.dumps(evidence)) > 60000:
                store.event("review_skipped", task_id=task.id, reason="Review context exceeds 60000 characters")
                return False
            review_id = store.reserve_review(task.id, evidence)
            directory = self.root / "reviews" / review_id
            atomic_json(directory / "request.json", {"model": config["review_model"], "evidence": evidence})
            try:
                result, usage = openai_review(evidence, config["review_model"], min(120, remaining))
                atomic_json(directory / "response.json", {"review": result.model_dump(), "usage": usage})
                store.finish_review(review_id, result, usage)
            except (OSError, ValueError, KeyError, TypeError) as error:
                store.fail_review(review_id, str(error)[:2000])
            return True
        return False

    def escalate_exhausted(self, store, rows):
        if not store.get("config").get("coding_ladder"):
            return False
        if len(store.jobs()) >= Manifest.model_validate(store.get("manifest")).max_jobs:
            return False
        for row in rows:
            if row["status"] != "human_review" or not row["current_job"]:
                continue
            if store.has_attempt_capacity(row["id"], json.loads(row["spec"]), row["attempts"]):
                continue
            job = store.job(row["current_job"])
            behavioral_failure = job["report"] and json.loads(job["report"])["outcome"] == "failed"
            unusable_output = not job["report"] and job["status"] in ("exited", "timed_out", "interrupted")
            if (behavioral_failure or unusable_output) and store.advance_tier(row["id"]):
                return True
        return False

    def check(self, store, candidate, check_ids, log_dir, remaining):
        config, manifest = store.get("config"), Manifest.model_validate(store.get("manifest"))
        return verify(candidate, self.root / "checks", check_ids,
                      mode=config["verifier"], worker_mode=config["worker"],
                      image=config["image"], timeout=min(manifest.check_timeout_seconds, remaining),
                      log_dir=log_dir, expected_script_hash=store.get("verifier_hash"))

    def verify_pending(self, store, row, remaining):
        task, job_id = Task.model_validate_json(row["spec"]), row["current_job"]
        candidate = self.root / "jobs" / job_id / "candidate"
        before = store.job(job_id)["artifact_hash"]
        if tree_hash(candidate) != before:
            store.status("human_review", "Pending candidate changed on disk; verification cannot resume")
            return False
        report = self.check(store, candidate, task.check_ids, candidate.parent / "verification", remaining)
        if tree_hash(candidate) != before:
            report = {"outcome": "error", "detail": "Verification changed candidate files"}
        store.checked(job_id, report)
        if report["outcome"] == "passed":
            store.accept(task.id, job_id)
        elif report["outcome"] == "failed":
            self.retry_or_review(store, row, json.dumps(report))
        else:
            # No model repair for infrastructure failures. Resume verifies the SAME candidate.
            store.status("blocked", json.dumps(report))
            return False
        return True

    def produce(self, store, row, remaining):
        task = Task.model_validate_json(row["spec"])
        manifest, config = Manifest.model_validate(store.get("manifest")), store.get("config")
        base = self.artifact(store)
        context = {}
        if base:
            for relative in manifest.allowed_paths:
                path = scoped_path(base, relative)
                if path.is_file():
                    context[relative] = path.read_text(encoding="utf-8")
        # On a behavioral failure, preserve the previous attempt's scoped edits.
        # Interrupted/unverified output is never reused as a repair base.
        repair_files = {}
        if row["status"] == "needs_repair" and row["current_job"]:
            previous = next((job for job in reversed(store.jobs()) if job["task_id"] == task.id
                             and job["report"] and json.loads(job["report"])["outcome"] == "failed"), None)
            if previous:
                previous_root = self.root / "jobs" / previous["id"] / "candidate"
                if tree_hash(previous_root) != previous["artifact_hash"]:
                    raise ValueError("Rejected candidate changed on disk")
                for relative in task.allowed_paths:
                    path = scoped_path(previous_root, relative)
                    if path.is_file():
                        repair_files[relative] = path.read_text(encoding="utf-8")
                context.update(repair_files)
        if sum(len(value) for value in context.values()) > manifest.context_char_limit:
            store.task_status(task.id, "human_review", "Context budget exceeded; split tasks or add retrieval")
            return
        tier_index = store.coding_tier(task.id)
        tier = CodingLadder.model_validate(config["coding_ladder"]).tiers[tier_index - 1] if tier_index else None
        timeout = min(manifest.worker_timeout_seconds, remaining)
        advice = [json.loads(r["response"])["review"] for r in store.reviews()
                  if r["task_id"] == task.id and r["status"] == "completed"]
        history = [{"attempt": job["attempt"], "status": job["status"],
                    "verification": json.loads(job["report"]) if job["report"] else None}
                   for job in store.jobs() if job["task_id"] == task.id]
        request = {
            "provider": "openai" if tier else config["worker"], "task": task.model_dump(),
            "application_contract": manifest.goal, "attempt": row["attempts"] + 1,
            "reviewer_advice": advice[-1] if advice else None,
            "previous_attempts": history[-5:] if tier else [],
            "context": context, "feedback": row["feedback"], "endpoint": config["endpoint"],
            "model": tier.model if tier else config["model"], "num_ctx": config["num_ctx"],
            "num_predict": tier.max_output_tokens if tier else config["num_predict"],
            "reasoning_effort": tier.reasoning_effort if tier else None,
            "timeout": max(1, timeout - 2), "coding_tier": tier_index,
        }
        if len(json.dumps(request).encode("utf-8")) > 100000:
            store.task_status(task.id, "human_review", "Coding request exceeds the 100000-byte envelope limit")
            return
        cloud = {"tier": tier_index, "model": tier.model, "reserved_usd": reservation_usd(request, tier)} if tier else None
        job_id, attempt = store.reserve(task.id, cloud=cloud)
        job_dir = self.root / "jobs" / job_id
        candidate = job_dir / "candidate"
        job_dir.mkdir(parents=True)
        if base:
            shutil.copytree(base, candidate)
        else:
            candidate.mkdir()
        for relative, content in repair_files.items():
            path = scoped_path(candidate, relative)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8", newline="\n")
        atomic_json(job_dir / "request.json", request)
        try:
            code, timed_out = run_worker(job_dir, timeout, lambda pid: store.spawned(job_id, pid))
            store.exited(job_id, code, "timed_out" if timed_out else "exited")
            if code or timed_out:
                error = read_log(job_dir / "error.json") or read_log(job_dir / "stderr.log")
                if tier and (timed_out or '"type": "ProviderUnavailable"' in error):
                    store.task_status(task.id, "provider_error", "Cloud provider unavailable; no automatic escalation. " + error[:2000])
                    return
                raise ValueError("Worker timed out" if timed_out else "Worker failed: " + error)
            response = json.loads((job_dir / "response.json").read_text(encoding="utf-8"))
            if tier:
                store.coding_usage(job_id, response.get("usage", {}))
            proposal = Proposal.model_validate(response["proposal"])
            if proposal.blocked_reason:
                self.retry_or_review(store, row, proposal.blocked_reason)
                return
            apply_proposal(candidate, proposal, task.allowed_paths)
            store.pending_check(task.id, job_id, tree_hash(candidate))
        except (OSError, ValueError, KeyError) as error:
            self.retry_or_review(store, row, str(error))

    def run(self, review_model=None, coding_ladder=None):
        with RunLock(self.root / ".lock"):
            store = Store(self.root)
            started = time.monotonic()
            elapsed = store.get("elapsed_seconds", 0)
            try:
                if coding_ladder:
                    store.enable_ladder(coding_ladder)
                if review_model:
                    with store.db:
                        config = store.get("config")
                        config.update(auto_review=True, review_model=review_model)
                        store._meta("config", config)
                        store._event("auto_review_enabled", {"model": review_model, "max_reviews": 2,
                                                             "max_reviews_per_task": 1, "extra_attempts_per_review": 2})
                if store.get("status") == "complete":
                    self.artifact(store)
                    return store.summary()
                manifest = Manifest.model_validate(store.get("manifest"))
                store.reconcile()
                store.status("running")
                while True:
                    remaining = manifest.max_run_seconds - elapsed - (time.monotonic() - started)
                    if remaining <= 0:
                        store.status("human_review", "Total active run time budget exhausted")
                        break
                    rows = store.tasks()
                    pending = next((row for row in rows if row["status"] == "awaiting_verification"), None)
                    if pending:
                        if not self.verify_pending(store, pending, remaining):
                            break
                        continue
                    if all(row["status"] == "accepted" for row in rows):
                        candidate = self.artifact(store)
                        before = tree_hash(candidate)
                        report = self.check(store, candidate, manifest.check_ids, self.root / "final-verification", remaining)
                        if tree_hash(candidate) != before:
                            report = {"outcome": "error", "detail": "Final verification changed artifact"}
                        store.event("final_verification", **report)
                        store.status("complete" if report["outcome"] == "passed" else
                                     "blocked" if report["outcome"] == "error" else "human_review", json.dumps(report))
                        break
                    accepted = {row["id"] for row in rows if row["status"] == "accepted"}
                    ready = next((row for row in rows if row["status"] in ("ready", "needs_repair")
                                  and set(json.loads(row["spec"])["depends_on"]) <= accepted), None)
                    if ready is None:
                        if self.review_exhausted(store, rows, remaining):
                            continue
                        if self.escalate_exhausted(store, rows):
                            continue
                        if any(row["status"] == "provider_error" for row in rows):
                            store.status("blocked", "Cloud provider failed or a paid call was interrupted; inspect task feedback")
                            break
                        store.status("human_review", "No runnable task; inspect task feedback and dependencies")
                        break
                    if len(store.jobs()) >= manifest.max_jobs:
                        store.status("human_review", "Global job budget exhausted")
                        break
                    self.produce(store, ready, remaining)
            except KeyboardInterrupt:
                store.reconcile()
                store.status("interrupted", "Stopped by user; use resume to continue")
            except (OSError, ValueError, RuntimeError) as error:
                store.reconcile()
                store.status("human_review", str(error))
            finally:
                with store.db:
                    store._meta("elapsed_seconds", elapsed + time.monotonic() - started)
                summary = store.summary()
                store.close()
            return summary


def export_run(root, destination):
    engine = Engine(root)
    with RunLock(engine.root / ".lock"):
        store = Store(engine.root)
        try:
            if store.get("status") != "complete":
                raise ValueError("Only a completed, verified run can be exported")
            candidate = engine.artifact(store)
            destination = Path(destination).resolve()
            if destination.is_relative_to(engine.root):
                raise ValueError("Export outside the run directory")
            shutil.copytree(candidate, destination)  # Deliberately refuses existing destinations.
            return destination
        finally:
            store.close()
