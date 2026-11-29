# Application Harness

A small, observable Python harness for building applications with a cloud planner and local coding workers. Failed tasks can escalate to cloud models that write repairs. The runtime owns scheduling, file scope, attempts, verification, recovery, and completion.

The example builds a SQLite notes HTTP API with create, list, and whole-word search operations. It has no browser UI. This is a learning implementation; the current execution environment supports Python applications using the standard library.

```mermaid
flowchart TD
    S[Application contract and trusted checks] --> P[Planner produces task DAG]
    P --> V[Validate scope and dependencies]
    V --> Q[Deterministic scheduler]
    Q --> W[Reserve attempt and spawn coder]
    W --> C[Validate files and prepare candidate]
    C --> T[Run acceptance checks]
    T -->|failed; attempts remain| W
    T -->|no verdict| B[Pause for infrastructure recovery]
    B --> T
    T -->|passed| A[Commit accepted artifact and task state]
    A --> Q
    T -->|attempts exhausted| L{Authorized cloud coding tier?}
    L -->|yes| W
    L -->|no| H[Human review with evidence]
    Q -->|all tasks accepted| F[Integrated verification]
    F -->|passed| D[Complete and export]
    F -->|failed| H
```

## Install and try it without model calls

Requires Python 3.11+ and Git. In PowerShell:

```powershell
git clone https://github.com/Ahmet-Yusuf-Ozturk/application-harness.git
cd application-harness
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
python -m app_harness demo --run-dir runs/first-demo
python -m app_harness status --run-dir runs/first-demo
python -m app_harness events --run-dir runs/first-demo
python -m app_harness export --run-dir runs/first-demo --out generated/my-notes
python generated/my-notes/server.py --port 8080 --db generated/my-notes/notes.sqlite3
```

On Linux/macOS, activate with `source .venv/bin/activate`; the remaining Python commands are the same. The demo replays known fixture proposals, including an intentional search bug followed by a repair. It needs no API credentials, Ollama, or Docker. Its HTTP checks need localhost socket access.

Use a new directory for each new run. Use `resume` to continue an existing one. Export requires a completed run and a destination that does not already exist.

## Run real coding workers

Install and start [Ollama](https://ollama.com/) and [Docker](https://docs.docker.com/get-started/get-docker/) separately. Docker must run Linux containers. Prepare the model and verifier image:

```powershell
ollama pull qwen2.5-coder:3b
docker pull python:3.11-slim
docker run --rm --network none python:3.11-slim python --version
python -m app_harness doctor
```

The harness does not start services or download models/images. `doctor` checks CLI discovery and Ollama availability; the Docker command above checks the daemon and image.

Start with the bundled plan to avoid a paid planning call:

```powershell
python -m app_harness run --plan app_harness/demo/plan.json --run-dir runs/notes-live --worker-model qwen2.5-coder:3b
python -m app_harness status --run-dir runs/notes-live
python -m app_harness resume --run-dir runs/notes-live
```

Workers emit full-file proposals. The broker enforces task-specific file permissions before Docker verifies the candidate. Workers cannot select arbitrary shell commands. Only one worker runs at a time.

## Choose a cloud planner

Copy `.env.example` to `.env` and fill the key for the provider you use. Existing environment variables take precedence. Keep `.env` local; Git ignores it. Use an exact API model ID available to your account and supporting the adapter's structured output format.

Choose one provider:

```powershell
python -m app_harness plan --provider openai --model "<OPENAI_MODEL_ID>" --allow-cloud --out plans/notes.json
# Or:
python -m app_harness plan --provider anthropic --model "<CLAUDE_MODEL_ID>" --allow-cloud --out plans/notes.json
```

Then use `--plan plans/notes.json` in a new `run`. Both providers return the same validated task DAG. An Ollama planner is also available with `--provider ollama`.

`--allow-cloud` authorizes sending the application manifest to the selected provider. Planning makes one call with bounded output size and timeout, without automatic paid retries. Planning has no dollar cap. The planner receives neither source files nor verifier implementation in this version.

## Enable cloud coding escalation

Review `config/coding-ladder.json`, including model IDs and token rates, before enabling it. The example config uses `gpt-4.1` followed by `gpt-6-astra`; check availability and pricing for your API account. Model IDs are configurable; a configured ID does not guarantee provider availability.

```powershell
python -m app_harness run --plan app_harness/demo/plan.json --run-dir runs/notes-ladder --worker-model qwen2.5-coder:3b --coding-ladder config/coding-ladder.json
# Or enable it on an existing run:
python -m app_harness resume --run-dir runs/notes-live --coding-ladder config/coding-ladder.json
```

This flag authorizes paid OpenAI coding calls. Cloud coders return complete replacement files and pass the same verification gate. Escalation belongs to the failing task: the next task starts with the local worker again.

The run persists an immutable ladder configuration. Defaults allow one attempt per cloud tier, four cloud coding calls in total, and $2 in reserved cost estimates. Reservations are consumed before dispatch and retained after failures. This is **not a guaranteed billing cap**: token counts are estimated and rates are configured manually. It excludes planning and optional review. Global job/time limits still apply.

Authentication, quota, unavailable-model, refusal, and transport errors pause the run instead of buying another model call. Interrupted cloud calls retain their reservation and are not silently replayed.

An optional reviewer can diagnose failures and grant bounded additional local repairs before escalation:

```powershell
python -m app_harness resume --run-dir runs/notes-live --auto-review --review-model "<OPENAI_REVIEW_MODEL_ID>"
```

Review allows one call per task and two per run, with two extra local attempts when retry is recommended. It has no dollar cap. Coding and review send scoped source and verification feedback to OpenAI. Only the trusted cloud client receives the API key; generated code runs in Docker without it.

## Reuse the workflow for another project

Keep the harness in this clone. Create a project directory containing a manifest and acceptance script, using `app_harness/demo/manifest.json` and `app_harness/demo/verify.py` as references.

1. Write the application's contract in `manifest.json`: behavior, approved relative paths, check IDs, verifier filename, and job/time limits.
2. Implement trusted checks before generation. The verifier receives the candidate directory followed by check IDs as arguments. Its last stdout line must be JSON with matching `check_ids` and a boolean `passed`; success also requires exit code zero. See the bundled script for detailed results and infrastructure-error reporting.
3. Generate a plan using your manifest, or write a plan matching `app_harness/demo/plan.json`'s schema. Each task declares dependencies, allowed files, checks, and maximum local attempts.
4. Run and export:

```powershell
python -m app_harness plan --spec projects/my-app/manifest.json --provider openai --model "<OPENAI_MODEL_ID>" --allow-cloud --out plans/my-app.json
python -m app_harness run --spec projects/my-app/manifest.json --plan plans/my-app.json --run-dir runs/my-app --worker-model qwen2.5-coder:3b
python -m app_harness export --run-dir runs/my-app --out generated/my-app
```

The engine does not yet provide a general environment/build adapter. Node/React apps, package installation, browser checks, and multi-file verifier dependencies require extending the execution layer; changing only the manifest is insufficient. The current verifier runs a single Python script in `python:3.11-slim` without external network access.

## State, recovery, and limits

- SQLite journals attempts, jobs, events, and accepted artifact pointers. Attempts commit before spawning; task acceptance and its artifact pointer commit together after verification.
- `awaiting_verification` preserves the candidate when verification infrastructure is unavailable. After fixing the environment, `resume` checks it without another coding attempt.
- Candidates have hashes and private directories. Export accepted output to edit it; do not modify stored snapshots.
- Docker uses a non-root user, read-only candidate/check mounts, no external network, and resource limits. Host execution is reserved for the bundled replay fixture.
- This is not a hostile-code security boundary or reward-hacking-proof grader. Candidate modules share the verifier process and could interfere with its report. Passing the suite is evidence about checked behavior, not proof of general correctness.
- Final integration failures stop for human review. Automatic replanning, reopening accepted tasks, parallel workers, and browser/repository discovery tools are not implemented.
- Attempts survive crashes. Active-time accounting checkpoints on orderly exits; abrupt process death can lose elapsed time. Stopping a client cannot guarantee cancellation of provider-side inference.

## Develop and test

```powershell
python -m pip install -e ".[dev]"
python -m pytest -q
```

Tests use mocked cloud responses and bundled fixtures; no paid calls are required. GitHub Actions runs them on Windows and Linux. Localhost tests may skip if the execution sandbox forbids sockets.

Start reading at `app_harness/engine.py`, then `store.py`, `models.py`, `verifier.py`, and `ladder.py`. The engine expresses the workflow in plain Python; no graph framework is required.

This project was developed while studying [Learn Harness Engineering](https://walkinglabs.github.io/learn-harness-engineering/en/). Personal learning records, generated applications, credentials, and run logs are excluded from this repository.
