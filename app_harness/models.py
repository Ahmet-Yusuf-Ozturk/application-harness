"""Contracts owned by the runtime, not by model-generated instructions."""

import re
from pathlib import PurePosixPath
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


def safe_relative(value: str) -> str:
    """Accept portable relative file paths, rejecting traversal and Windows aliases."""
    path = PurePosixPath(value)
    if (not value or value != path.as_posix() or path.is_absolute()
            or any(part in (".", "..") for part in path.parts)
            or any(char in value for char in '\\:\x00<>"|?*')
            or any(ord(char) < 32 for char in value)
            or any(part.endswith((" ", ".")) for part in path.parts)):
        raise ValueError(f"Unsafe relative path: {value!r}")
    reserved = {"CON", "PRN", "AUX", "NUL"} | {
        f"{prefix}{n}" for prefix in ("COM", "LPT") for n in range(1, 10)
    }
    if any(part.split(".")[0].upper() in reserved for part in path.parts):
        raise ValueError("Reserved Windows filename")
    return value


def identifier(value: str) -> str:
    if not re.fullmatch(r"[a-z][a-z0-9_-]{0,47}", value):
        raise ValueError(f"Invalid identifier: {value!r}")
    return value


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Task(Contract):
    id: str
    goal: Annotated[str, Field(min_length=1, max_length=6000)]
    allowed_paths: Annotated[list[str], Field(min_length=1, max_length=12)]
    depends_on: list[str]
    check_ids: Annotated[list[str], Field(min_length=1)]
    max_attempts: Annotated[int, Field(ge=1, le=5)]

    _id = field_validator("id")(identifier)

    @field_validator("allowed_paths")
    @classmethod
    def paths(cls, values):
        for value in values:
            safe_relative(value)
        if len({v.casefold() for v in values}) != len(values):
            raise ValueError("Duplicate or case-colliding paths")
        return values


class Plan(Contract):
    summary: Annotated[str, Field(min_length=1, max_length=4000)]
    tasks: Annotated[list[Task], Field(min_length=1, max_length=24)]

    @model_validator(mode="after")
    def graph(self):
        ids = {task.id for task in self.tasks}
        if len(ids) != len(self.tasks):
            raise ValueError("Duplicate task IDs")
        done = set()
        pending = list(self.tasks)
        while pending:
            ready = [task for task in pending if set(task.depends_on) <= done]
            if not ready:
                raise ValueError("Cyclic or unknown task dependency")
            for task in ready:
                done.add(task.id)
                pending.remove(task)
        return self


class Manifest(Contract):
    name: str
    goal: Annotated[str, Field(min_length=1, max_length=12000)]
    allowed_paths: Annotated[list[str], Field(min_length=1, max_length=24)]
    check_ids: Annotated[list[str], Field(min_length=1)]
    verifier_script: str
    worker_timeout_seconds: Annotated[int, Field(ge=1, le=600)] = 120
    check_timeout_seconds: Annotated[int, Field(ge=1, le=300)] = 30
    max_run_seconds: Annotated[int, Field(ge=1, le=7200)] = 900
    max_jobs: Annotated[int, Field(ge=1, le=100)] = 12
    context_char_limit: Annotated[int, Field(ge=1000, le=60000)] = 12000

    _name = field_validator("name")(identifier)
    _verifier = field_validator("verifier_script")(safe_relative)

    @field_validator("allowed_paths")
    @classmethod
    def paths(cls, values):
        return Task.paths(values)

    @field_validator("check_ids")
    @classmethod
    def checks(cls, values):
        for value in values:
            identifier(value)
        if len(values) != len(set(values)):
            raise ValueError("Duplicate check IDs")
        return values


class FileChange(Contract):
    path: str
    content: Annotated[str, Field(max_length=64000)]

    _path = field_validator("path")(safe_relative)


class Proposal(Contract):
    summary: Annotated[str, Field(max_length=4000)]
    files: Annotated[list[FileChange], Field(max_length=12)]
    blocked_reason: Annotated[str, Field(max_length=4000)]

    @model_validator(mode="after")
    def payload(self):
        if self.blocked_reason and self.files:
            raise ValueError("A blocked result cannot also submit files")
        if not self.blocked_reason and not self.files:
            raise ValueError("Provide files or a blocker")
        paths = [item.path.casefold() for item in self.files]
        if len(paths) != len(set(paths)):
            raise ValueError("Duplicate changed paths")
        if sum(len(item.content.encode("utf-8")) for item in self.files) > 128000:
            raise ValueError("Proposal exceeds total byte limit")
        return self


def validate_plan(plan: Plan, manifest: Manifest) -> None:
    covered = set()
    for task in plan.tasks:
        if not set(task.allowed_paths) <= set(manifest.allowed_paths):
            raise ValueError(f"Task {task.id} exceeds approved file scope")
        if not set(task.check_ids) <= set(manifest.check_ids):
            raise ValueError(f"Task {task.id} refers to an unknown check")
        covered.update(task.check_ids)
    if covered != set(manifest.check_ids):
        raise ValueError("Plan must cover every required acceptance check")

