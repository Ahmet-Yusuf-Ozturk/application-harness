"""SQLite is the source of truth; artifacts are committed by reference."""

import json
import sqlite3
import uuid
from .ladder import CodingLadder
from datetime import datetime, timezone
from pathlib import Path


def now():
    return datetime.now(timezone.utc).isoformat()


class Store:
    def __init__(self, root: Path):
        self.root = root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.root / "state.sqlite3", timeout=5)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS tasks (
                id TEXT PRIMARY KEY, position INTEGER, spec TEXT NOT NULL,
                status TEXT NOT NULL, attempts INTEGER NOT NULL DEFAULT 0,
                feedback TEXT NOT NULL DEFAULT '', current_job TEXT);
            CREATE TABLE IF NOT EXISTS jobs (
                id TEXT PRIMARY KEY, task_id TEXT NOT NULL, attempt INTEGER NOT NULL,
                status TEXT NOT NULL, pid INTEGER, started TEXT NOT NULL, finished TEXT,
                exit_code INTEGER, artifact_hash TEXT, report TEXT);
            CREATE TABLE IF NOT EXISTS events (
                sequence INTEGER PRIMARY KEY AUTOINCREMENT, at TEXT NOT NULL,
                kind TEXT NOT NULL, payload TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS reviews (
                id TEXT PRIMARY KEY, task_id TEXT UNIQUE NOT NULL,
                status TEXT NOT NULL, evidence TEXT NOT NULL, response TEXT,
                started TEXT NOT NULL, finished TEXT);
            CREATE TABLE IF NOT EXISTS coding_calls (
                job_id TEXT PRIMARY KEY, task_id TEXT NOT NULL, tier INTEGER NOT NULL,
                model TEXT NOT NULL, reserved_usd REAL NOT NULL, usage TEXT);
        """)

    def close(self):
        self.db.close()

    def _meta(self, key, value):
        self.db.execute("INSERT OR REPLACE INTO metadata VALUES (?, ?)",
                        (key, json.dumps(value)))

    def get(self, key, default=None):
        row = self.db.execute("SELECT value FROM metadata WHERE key=?", (key,)).fetchone()
        return json.loads(row[0]) if row else default

    def _event(self, kind, payload):
        self.db.execute("INSERT INTO events(at,kind,payload) VALUES (?,?,?)",
                        (now(), kind, json.dumps(payload)))

    def event(self, kind, **payload):
        with self.db:
            self._event(kind, payload)

    def initialize(self, manifest, plan, config, verifier_hash):
        if self.get("manifest") is not None:
            raise ValueError("Run already exists; use resume")
        with self.db:
            for key, value in {"manifest": manifest.model_dump(), "plan": plan.model_dump(),
                               "config": config, "verifier_hash": verifier_hash,
                               "status": "ready", "artifact": None}.items():
                self._meta(key, value)
            for position, task in enumerate(plan.tasks):
                self.db.execute("INSERT INTO tasks(id,position,spec,status) VALUES (?,?,?,?)",
                                (task.id, position, task.model_dump_json(), "ready"))
            self._event("run_initialized", {"task_count": len(plan.tasks), "mode": config["worker"]})

    def tasks(self):
        return [dict(row) for row in self.db.execute("SELECT * FROM tasks ORDER BY position")]

    def jobs(self):
        return [dict(row) for row in self.db.execute("SELECT * FROM jobs ORDER BY started")]

    def job(self, job_id):
        row = self.db.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
        if row is None:
            raise ValueError("Unknown job")
        return dict(row)

    def reserve(self, task_id, cloud=None):
        job_id = "job-" + uuid.uuid4().hex[:12]
        with self.db:
            row = self.db.execute("SELECT attempts,spec FROM tasks WHERE id=?", (task_id,)).fetchone()
            attempt = row[0] + 1
            if cloud:
                ladder = CodingLadder.model_validate(self.get("config")["coding_ladder"])
                tier = self.coding_tier(task_id)
                calls = self.coding_calls()
                if tier < 1 or cloud["tier"] != tier or cloud["model"] != ladder.tiers[tier - 1].model:
                    raise ValueError("Cloud job does not match active coding tier")
                if not self.has_attempt_capacity(task_id, json.loads(row[1]), row[0]):
                    raise ValueError("Coding tier attempt budget exhausted")
                if len(calls) >= ladder.max_cloud_calls or (
                    sum(call["reserved_usd"] for call in calls) + cloud["reserved_usd"] > ladder.max_reserved_usd
                ):
                    raise ValueError("Cloud coding call or reservation budget exhausted")
                self.db.execute("INSERT INTO coding_calls(job_id,task_id,tier,model,reserved_usd) VALUES (?,?,?,?,?)",
                                (job_id, task_id, tier, cloud["model"], cloud["reserved_usd"]))
            elif self.coding_tier(task_id) > 0:
                raise ValueError("Active cloud tier requires a paid-call reservation")
            elif attempt > self.attempt_limit(task_id, json.loads(row[1])):
                raise ValueError("Attempt budget exhausted")
            self.db.execute("UPDATE tasks SET attempts=?,status='running',current_job=? WHERE id=?",
                            (attempt, job_id, task_id))
            self.db.execute("INSERT INTO jobs(id,task_id,attempt,status,started) VALUES (?,?,?,?,?)",
                            (job_id, task_id, attempt, "starting", now()))
            self._event("attempt_reserved", {"task_id": task_id, "job_id": job_id, "attempt": attempt})
        return job_id, attempt

    def attempt_limit(self, task_id, spec):
        return spec["max_attempts"] + self.get("review_grants", {}).get(task_id, 0)

    def coding_tier(self, task_id):
        return self.get("coding_tiers", {}).get(task_id, 0)

    def coding_calls(self):
        return [dict(row) for row in self.db.execute("SELECT * FROM coding_calls ORDER BY rowid")]

    def has_attempt_capacity(self, task_id, spec, attempts):
        tier = self.coding_tier(task_id)
        if tier == 0:
            return attempts < self.attempt_limit(task_id, spec)
        ladder = CodingLadder.model_validate(self.get("config")["coding_ladder"])
        used = sum(1 for call in self.coding_calls() if call["task_id"] == task_id and call["tier"] == tier)
        return used < ladder.tiers[tier - 1].attempts

    def enable_ladder(self, ladder):
        config = self.get("config")
        if config["worker"] != "ollama" or config["verifier"] != "docker":
            raise ValueError("Cloud coding requires Ollama baseline and Docker verification")
        existing = config.get("coding_ladder")
        if existing and existing != ladder.model_dump():
            raise ValueError("A run's enabled coding ladder is immutable; budgets cannot be reset by resume")
        if not existing:
            with self.db:
                config["coding_ladder"] = ladder.model_dump()
                self._meta("config", config)
                self._event("coding_ladder_enabled", ladder.model_dump())

    def advance_tier(self, task_id):
        ladder = CodingLadder.model_validate(self.get("config")["coding_ladder"])
        tiers = self.get("coding_tiers", {})
        current = tiers.get(task_id, 0)
        if current >= len(ladder.tiers):
            return False
        with self.db:
            tiers[task_id] = current + 1
            self._meta("coding_tiers", tiers)
            self.db.execute("UPDATE tasks SET status='needs_repair' WHERE id=?", (task_id,))
            self._event("coding_tier_advanced", {"task_id": task_id, "tier": current + 1,
                                                 "model": ladder.tiers[current].model})
        return True

    def coding_usage(self, job_id, usage):
        with self.db:
            self.db.execute("UPDATE coding_calls SET usage=? WHERE job_id=?", (json.dumps(usage), job_id))
            self._event("coding_usage", {"job_id": job_id, "usage": usage})

    def reviews(self):
        return [dict(row) for row in self.db.execute("SELECT * FROM reviews ORDER BY started")]

    def reserve_review(self, task_id, evidence):
        config = self.get("config")
        if not config.get("auto_review") or len(self.reviews()) >= 2:
            raise ValueError("Cloud review budget unavailable or exhausted")
        review_id = "review-" + uuid.uuid4().hex[:12]
        with self.db:
            self.db.execute("INSERT INTO reviews(id,task_id,status,evidence,started) VALUES (?,?,?,?,?)",
                            (review_id, task_id, "reserved", json.dumps(evidence), now()))
            self._event("review_reserved", {"review_id": review_id, "task_id": task_id,
                                           "model": config["review_model"]})
        return review_id

    def finish_review(self, review_id, result, usage):
        """Commit reviewer result and bounded retry grant together; never reset attempts."""
        with self.db:
            review = self.db.execute("SELECT task_id,status FROM reviews WHERE id=?", (review_id,)).fetchone()
            if not review or review[1] != "reserved":
                raise ValueError("Review already settled or unknown")
            task_id = review[0]
            task = self.db.execute("SELECT feedback,status FROM tasks WHERE id=?", (task_id,)).fetchone()
            if task[1] != "human_review":
                raise ValueError("Task no longer waiting for review")
            payload = {"review": result.model_dump(), "usage": usage}
            self.db.execute("UPDATE reviews SET status='completed',response=?,finished=? WHERE id=?",
                            (json.dumps(payload), now(), review_id))
            if result.decision == "retry":
                grants = self.get("review_grants", {})
                grants[task_id] = 2
                self._meta("review_grants", grants)
                advice = "Cloud reviewer diagnosis: " + result.diagnosis + "\nRepair instructions: " + result.repair_instructions
                feedback = json.dumps({"previous_verification": task[0], "reviewer_advice": advice})
                self.db.execute("UPDATE tasks SET status='needs_repair',feedback=? WHERE id=?", (feedback, task_id))
            self._event("review_completed", {"review_id": review_id, "task_id": task_id, **payload,
                                             "extra_attempts": 2 if result.decision == "retry" else 0})

    def fail_review(self, review_id, error):
        with self.db:
            self.db.execute("UPDATE reviews SET status='error',response=?,finished=? WHERE id=?",
                            (json.dumps({"error": error}), now(), review_id))
            self._event("review_error", {"review_id": review_id, "error": error})

    def spawned(self, job_id, pid):
        with self.db:
            self.db.execute("UPDATE jobs SET status='running',pid=? WHERE id=?", (pid, job_id))
            self._event("worker_spawned", {"job_id": job_id, "pid": pid})

    def exited(self, job_id, code, status="exited"):
        with self.db:
            self.db.execute("UPDATE jobs SET status=?,exit_code=?,finished=? WHERE id=?",
                            (status, code, now(), job_id))
            self._event("worker_reaped", {"job_id": job_id, "exit_code": code, "status": status})

    def task_status(self, task_id, status, feedback=""):
        with self.db:
            self.db.execute("UPDATE tasks SET status=?,feedback=? WHERE id=?", (status, feedback, task_id))
            self._event("task_status", {"task_id": task_id, "status": status, "feedback": feedback})

    def pending_check(self, task_id, job_id, artifact_hash):
        with self.db:
            self.db.execute("UPDATE tasks SET status='awaiting_verification' WHERE id=?", (task_id,))
            self.db.execute("UPDATE jobs SET status='awaiting_verification',artifact_hash=? WHERE id=?",
                            (artifact_hash, job_id))

    def checked(self, job_id, report):
        with self.db:
            self.db.execute("UPDATE jobs SET report=? WHERE id=?", (json.dumps(report), job_id))
            self._event("verification", {"job_id": job_id, **report})

    def accept(self, task_id, job_id):
        # Candidate files already exist. One transaction commits status and the artifact pointer.
        with self.db:
            self.db.execute("UPDATE tasks SET status='accepted',feedback='' WHERE id=?", (task_id,))
            self.db.execute("UPDATE jobs SET status='accepted' WHERE id=?", (job_id,))
            self._meta("artifact", job_id)
            self._event("task_accepted", {"task_id": task_id, "job_id": job_id})

    def status(self, value, reason=""):
        with self.db:
            self._meta("status", value)
            self._meta("reason", reason)
            self._event("run_status", {"status": value, "reason": reason})

    def reconcile(self):
        """No replay of an uncertain call: retain its consumed attempt and job evidence."""
        for review in self.reviews():
            if review["status"] == "reserved":
                self.fail_review(review["id"], "Supervisor interrupted during review; call budget retained, not replayed")
        for task in self.tasks():
            if task["status"] == "running":
                with self.db:
                    self.db.execute("UPDATE jobs SET status='interrupted',finished=? WHERE id=?",
                                    (now(), task["current_job"]))
                if any(call["job_id"] == task["current_job"] for call in self.coding_calls()):
                    self.task_status(task["id"], "provider_error", "Cloud worker interrupted; reserved call retained. No automatic repeat.")
                    continue
                state = "needs_repair" if self.has_attempt_capacity(task["id"], json.loads(task["spec"]), task["attempts"]) else "human_review"
                self.task_status(task["id"], state,
                                 "Supervisor interrupted; attempt consumed. Unaccepted candidate not promoted.")

    def summary(self):
        return {
            "status": self.get("status"), "reason": self.get("reason", ""),
            "artifact": str(self.root / "jobs" / self.get("artifact") / "candidate") if self.get("artifact") else None,
            "tasks": [{"id": t["id"], "status": t["status"], "attempts": t["attempts"],
                       "feedback": t["feedback"]} for t in self.tasks()],
            "job_count": len(self.jobs()),
            "coding_ladder": {"tiers_by_task": self.get("coding_tiers", {}),
                              "cloud_calls": len(self.coding_calls()),
                              "reserved_usd": round(sum(call["reserved_usd"] for call in self.coding_calls()), 6),
                              "calls": [{**call, "usage": json.loads(call["usage"]) if call["usage"] else None}
                                        for call in self.coding_calls()]},
            "reviews": [{"id": r["id"], "task_id": r["task_id"], "status": r["status"],
                         "result": json.loads(r["response"]) if r["response"] else None} for r in self.reviews()],
        }

    def events(self):
        return [{"sequence": row[0], "at": row[1], "kind": row[2], "payload": json.loads(row[3])}
                for row in self.db.execute("SELECT * FROM events ORDER BY sequence")]

