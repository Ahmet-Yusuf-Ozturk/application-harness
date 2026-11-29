"""Protected behavioral checks. Candidate source is never allowed to edit this file."""

import importlib
import json
import sys
import tempfile
import threading
import urllib.error
import urllib.request
from pathlib import Path


def storage_checks(root):
    notes = importlib.import_module("notes")
    with tempfile.TemporaryDirectory() as directory:
        db = Path(directory) / "notes.sqlite3"
        assert notes.list_notes(db) == [], "New database must be empty"
        a = notes.create_note(db, "team meeting tomorrow")
        b = notes.create_note(db, "buy groceries")
        c = notes.create_note(db, "Meeting notes from monday")
        assert len({a["id"], b["id"], c["id"]}) == 3, "IDs must be unique"
        assert notes.list_notes(db) == [a, b, c], "Notes must persist in insertion order"
        assert notes.list_notes(db, "meeting") == [a, c], "Search must include all and only matching notes"
        assert notes.list_notes(db, "groceries") == [b], "Search must generalize beyond meeting"
        assert notes.list_notes(db, "holiday") == [], "Nonmatching query must be empty"
        assert notes.list_notes(db, "meet") == [], "Search must match whole words"
        assert notes.list_notes(db, "") == [], "Empty query must return no matches"
        try:
            notes.create_note(db, "  ")
        except ValueError:
            pass
        else:
            raise AssertionError("Blank notes must be rejected")


def api_checks(root):
    module = importlib.import_module("server")
    with tempfile.TemporaryDirectory() as directory:
        db = Path(directory) / "notes.sqlite3"
        server = module.make_server(db, host="127.0.0.1", port=0)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()

        def request(path, body=None):
            url = f"http://127.0.0.1:{server.server_port}{path}"
            data = json.dumps(body).encode() if body is not None else None
            request = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
            # Ignore proxy environment for loopback checks.
            with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(request, timeout=3) as response:
                return response.status, json.load(response)

        try:
            assert request("/health") == (200, {"status": "ok"})
            status, a = request("/notes", {"text": "team meeting"})
            assert status == 201 and a["text"] == "team meeting"
            status, b = request("/notes", {"text": "buy groceries"})
            assert status == 201
            assert request("/notes") == (200, [a, b])
            assert request("/notes?q=meeting") == (200, [a])
            assert request("/notes?q=missing") == (200, [])
            for path, body, expected in [("/notes", {"text": ""}, 400), ("/unknown", None, 404)]:
                try:
                    request(path, body)
                except urllib.error.HTTPError as error:
                    assert error.code == expected
                else:
                    raise AssertionError(f"Expected HTTP {expected} for {path}")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=3)
        # New server instance must see the same saved data.
        server = module.make_server(db, host="127.0.0.1", port=0)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            assert request("/notes") == (200, [a, b]), "Data lost after server restart"
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=3)


def main():
    root = Path(sys.argv[1]).resolve()
    check_ids = sys.argv[2:]
    checks = {"storage": storage_checks, "api": api_checks}
    if not check_ids or not set(check_ids) <= set(checks):
        raise ValueError("Unknown or empty check selection")
    sys.path.insert(0, str(root))
    report = {"check_ids": check_ids, "passed": True, "results": []}
    for name in check_ids:
        try:
            checks[name](root)
            report["results"].append({"check": name, "passed": True})
        except PermissionError as error:
            report["passed"] = False
            report["infrastructure_error"] = str(error)
            report["results"].append({"check": name, "passed": False, "error": str(error)})
        except urllib.error.URLError as error:
            report["passed"] = False
            if isinstance(error.reason, PermissionError) or getattr(error.reason, "winerror", None) == 10013:
                report["infrastructure_error"] = str(error)
            report["results"].append({"check": name, "passed": False, "error": str(error)})
        except Exception as error:
            report["passed"] = False
            report["results"].append({"check": name, "passed": False,
                                      "error": f"{type(error).__name__}: {error}"})
    print(json.dumps(report), flush=True)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
