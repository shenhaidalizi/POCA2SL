from __future__ import annotations

import hashlib
import json
import math
import re
import time
from datetime import datetime, timezone
from pathlib import Path


class AgentError(Exception):
    pass


class IdentityError(AgentError):
    pass


class BudgetError(AgentError):
    pass


def now():
    return datetime.now(timezone.utc).isoformat()


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if hasattr(value, "item"):
        return clean(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def dumps(value):
    return json.dumps(clean(value), ensure_ascii=False, allow_nan=False, sort_keys=True)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(clean(value), ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


AGENT_PACKAGE = Path(__file__).resolve().parent


def agent_source_files():
    return sorted([*AGENT_PACKAGE.rglob("*.py"), *(AGENT_PACKAGE / "schemas").glob("*.json")])


def code_fingerprints():
    return {str(path.relative_to(AGENT_PACKAGE)): sha(path) for path in agent_source_files()}


def text_sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def within(root, relative):
    root = Path(root).resolve()
    p = (root / relative).resolve()
    if not p.is_relative_to(root):
        raise AgentError("path_outside_approved_root")
    return p


def pointer(value, path):
    if not isinstance(path, str) or not path.startswith("/"):
        raise AgentError("invalid_JSON_pointer")
    for key in path[1:].split("/"):
        key = key.replace("~1", "/").replace("~0", "~")
        value = value[int(key)] if isinstance(value, list) else value[key]
    return value


def safe_id(value):
    if not re.fullmatch(r"[A-Za-z0-9_.-]{1,100}", value):
        raise AgentError("invalid_identifier")
    return value


class Budget:
    def __init__(self, config):
        self.config = config
        self.started = time.monotonic()
        self.counts = {k: 0 for k in ["tool_decisions", "queries", "publications", "http_requests", "revisions", "llm_calls", "tokens"]}

    def remaining_seconds(self):
        remaining = self.config["timeout_seconds"] - (time.monotonic() - self.started)
        if remaining <= 0:
            raise BudgetError("run_timeout")
        return remaining

    def take(self, key, count=1):
        self.remaining_seconds()
        limit = self.config.get("max_" + key)
        if limit is not None and self.counts[key] + count > limit:
            raise BudgetError("budget_exceeded:" + key)
        self.counts[key] += count


class Trace:
    def __init__(self, root):
        self.path = Path(root) / "trace.jsonl"

    def add(self, event, **data):
        with self.path.open("a", encoding="utf-8") as f:
            f.write(dumps({"time": now(), "event": event, **data}) + "\n")
