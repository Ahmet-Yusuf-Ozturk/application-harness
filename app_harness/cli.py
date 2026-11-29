"""Command-line entry points; no model/server downloads happen automatically."""

import argparse
import json
import shutil
import sys
import urllib.request
from pathlib import Path

from .engine import DEMO, Engine, create_run, export_run
from .environment import load_credentials
from .files import atomic_json
from .models import Manifest, validate_plan
from .ladder import CodingLadder
from .providers import cloud_plan, local_endpoint, ollama_plan
from .store import Store


def runtime_config(args, demo=False):
    return {"worker": "replay" if demo else "ollama", "verifier": "fixture" if demo else "docker",
            "endpoint": getattr(args, "endpoint", "http://127.0.0.1:11434"),
            "model": getattr(args, "worker_model", "qwen2.5-coder:3b"),
            "num_ctx": 4096, "num_predict": 2048,
            "image": "python:3.11-slim",
            "auto_review": False if demo else getattr(args, "auto_review", False),
            "review_model": getattr(args, "review_model", "gpt-4.1-mini")}


def parser():
    root = argparse.ArgumentParser(description="A bounded application-building harness")
    commands = root.add_subparsers(dest="command", required=True)
    demo = commands.add_parser("demo", help="Run known offline fixtures, including an intentional search bug")
    demo.add_argument("--run-dir", type=Path, default=Path("runs/notes-demo"))
    plan = commands.add_parser("plan", help="Ask a selected provider for a validated plan (one model call)")
    plan.add_argument("--provider", choices=("openai", "anthropic", "ollama"), required=True)
    plan.add_argument("--spec", type=Path, default=DEMO / "manifest.json")
    plan.add_argument("--out", type=Path, required=True)
    plan.add_argument("--model", required=True, help="Exact API model ID or Ollama tag for the selected provider")
    plan.add_argument("--endpoint", default="http://127.0.0.1:11434")
    plan.add_argument("--allow-cloud", action="store_true")
    plan.add_argument("--max-output-tokens", type=int, default=4096,
                      help="Direct API output budget, 256-16384 (not a dollar spending cap)")
    run = commands.add_parser("run", help="Execute a plan with a local Ollama coding worker")
    run.add_argument("--spec", type=Path, default=DEMO / "manifest.json")
    run.add_argument("--plan", type=Path, required=True)
    run.add_argument("--run-dir", type=Path, required=True)
    run.add_argument("--worker-model", default="qwen2.5-coder:3b")
    run.add_argument("--endpoint", default="http://127.0.0.1:11434")
    run.add_argument("--auto-review", action="store_true", help="Authorize bounded OpenAI diagnosis after worker exhaustion")
    run.add_argument("--review-model", default="gpt-4.1-mini")
    run.add_argument("--coding-ladder", type=Path, help="Authorize cloud coding tiers and budgets from this JSON file")
    for name in ("resume", "status", "events", "export"):
        command = commands.add_parser(name)
        command.add_argument("--run-dir", type=Path, required=True)
        if name == "export":
            command.add_argument("--out", type=Path, required=True)
        if name == "resume":
            command.add_argument("--auto-review", action="store_true", help="Persistently enable bounded OpenAI review for this run")
            command.add_argument("--review-model", default="gpt-4.1-mini")
            command.add_argument("--coding-ladder", type=Path, help="Enable a persisted cloud coding ladder for this run")
    doctor = commands.add_parser("doctor", help="Read-only runtime availability check")
    doctor.add_argument("--endpoint", default="http://127.0.0.1:11434")
    return root


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        if args.command in ("plan", "run", "resume"):
            load_credentials()
        if args.command == "doctor":
            result = {"python": sys.version.split()[0], "ollama_cli": shutil.which("ollama"),
                      "docker_cli": shutil.which("docker")}
            try:
                with urllib.request.urlopen(local_endpoint(args.endpoint) + "/api/tags", timeout=3) as response:
                    models = json.load(response).get("models", [])
                result["ollama"] = "available"
                result["models"] = [model["name"] for model in models]
            except (OSError, ValueError) as error:
                result["ollama"] = str(error)
        elif args.command == "plan":
            if args.out.exists():
                raise ValueError("Plan output already exists; choose a new filename")
            manifest = Manifest.model_validate_json(args.spec.read_text(encoding="utf-8"))
            if args.provider == "ollama":
                plan, usage = ollama_plan(manifest, args.model, endpoint=args.endpoint, allow_cloud=args.allow_cloud)
            else:
                plan, usage = cloud_plan(args.provider, manifest, args.model, allow_cloud=args.allow_cloud,
                                         max_output_tokens=args.max_output_tokens)
            validate_plan(plan, manifest)
            atomic_json(args.out, plan.model_dump())
            result = {"plan": str(args.out.resolve()), "provider": args.provider,
                      "model": args.model, "usage": usage}
        elif args.command in ("demo", "run"):
            demo = args.command == "demo"
            ladder = CodingLadder.model_validate_json(args.coding_ladder.read_text(encoding="utf-8")) if not demo and args.coding_ladder else None
            if not demo:
                local_endpoint(args.endpoint)
                if args.worker_model.endswith(":cloud"):
                    raise ValueError("Use a local coding model; cloud models are reserved for planning")
            directory = create_run(args.run_dir, DEMO / "manifest.json" if demo else args.spec,
                                   DEMO / "plan.json" if demo else args.plan, runtime_config(args, demo))
            result = Engine(directory).run(coding_ladder=ladder)
        elif args.command == "resume":
            ladder = CodingLadder.model_validate_json(args.coding_ladder.read_text(encoding="utf-8")) if args.coding_ladder else None
            result = Engine(args.run_dir).run(review_model=args.review_model if args.auto_review else None, coding_ladder=ladder)
        elif args.command == "export":
            result = {"exported": str(export_run(args.run_dir, args.out))}
        else:
            Engine(args.run_dir)  # Validate existence before opening SQLite.
            store = Store(args.run_dir)
            try:
                result = store.summary() if args.command == "status" else store.events()
            finally:
                store.close()
        print(json.dumps(result, indent=2))
        if isinstance(result, dict) and result.get("status") in ("human_review", "blocked", "interrupted"):
            return 2
        return 0
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        print(json.dumps({"error": str(error)}), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
