"""Short-lived worker process. It can return text, not execute generated code."""

import json
import sys
from pathlib import Path

from .files import atomic_json
from .models import Proposal
from .providers import ollama_proposal, openai_proposal


def replay_proposal(request):
    """Known fixtures exercise the runtime offline; this is NOT model inference."""
    solution_root = Path(__file__).parent / "demo" / "solutions"
    files = []
    for relative in request["task"]["allowed_paths"]:
        if relative not in ("notes.py", "server.py"):
            raise ValueError("Replay worker only supports the bundled notes demo")
        content = (solution_root / relative).read_text(encoding="utf-8")
        if relative == "notes.py" and request["attempt"] == 1:
            content = content.replace("if word in note['text'].lower().split()", "if True")
        files.append({"path": relative, "content": content})
    return Proposal(summary="Deterministic offline fixture", files=files, blocked_reason=""), {"fixture": True}


def main():
    job = Path(sys.argv[1]).resolve()
    request = json.loads((job / "request.json").read_text(encoding="utf-8"))
    try:
        if request["provider"] == "replay":
            proposal, usage = replay_proposal(request)
        elif request["provider"] == "ollama":
            proposal, usage = ollama_proposal(request)
        elif request["provider"] == "openai":
            proposal, usage = openai_proposal(request)
        else:
            raise ValueError("Unknown worker provider")
        atomic_json(job / "response.json", {"proposal": proposal.model_dump(), "usage": usage})
    except Exception as error:
        # Never persist environment variables, authorization headers, or exception response bodies.
        atomic_json(job / "error.json", {"type": type(error).__name__, "message": str(error)[:1200]})
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
