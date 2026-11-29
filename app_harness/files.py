"""Small filesystem boundary and reproducible artifact hashing."""

import hashlib
import json
import os
from pathlib import Path

from .models import Proposal, safe_relative


def atomic_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def scoped_path(root: Path, relative: str) -> Path:
    safe_relative(relative)
    root = root.resolve()
    candidate = root / relative
    current = root
    for part in Path(relative).parts:
        current = current / part
        if current.is_symlink():
            raise ValueError("Symlink paths are not allowed")
        if hasattr(current, "is_junction") and current.is_junction():
            raise ValueError("Junction paths are not allowed")
        # Windows Python 3.11 lacks Path.is_junction().
        if os.name == "nt" and current.exists():
            if current.lstat().st_file_attributes & 0x400:
                raise ValueError("Reparse points are not allowed")
    if not candidate.resolve().is_relative_to(root):
        raise ValueError("Path escapes workspace")
    return candidate


def tree_hash(root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError("Symlinks cannot enter an artifact")
        if path.is_file():
            relative = path.relative_to(root).as_posix()
            checked = scoped_path(root, relative)
            digest.update(relative.encode() + b"\0")
            digest.update(hashlib.sha256(checked.read_bytes()).digest())
    return digest.hexdigest()


def apply_proposal(root: Path, proposal: Proposal, allowed_paths: list[str]) -> None:
    # Validate the complete proposal before writing any file.
    for change in proposal.files:
        if change.path not in allowed_paths:
            raise ValueError(f"Worker cannot write {change.path}")
        scoped_path(root, change.path)
    for change in proposal.files:
        path = scoped_path(root, change.path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(change.content, encoding="utf-8", newline="\n")


class RunLock:
    """One supervisor owns a run directory; OS releases the lock on exit."""

    def __init__(self, path: Path):
        self.path = path
        self.stream = None

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.stream = self.path.open("a+b")
        self.stream.seek(0, 2)
        if self.stream.tell() == 0:
            self.stream.write(b"0")
            self.stream.flush()
        self.stream.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(self.stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            self.stream.close()
            raise RuntimeError("Another supervisor already owns this run") from error
        return self

    def __exit__(self, *args):
        self.stream.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(self.stream.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(self.stream.fileno(), fcntl.LOCK_UN)
        self.stream.close()
