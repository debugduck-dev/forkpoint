"""Small pure helpers: scrubbing secrets, hashing requests, short diffs."""
from __future__ import annotations

import hashlib
import json
import re
from typing import Any, Iterable, Iterator

SCRUBBED = "[scrubbed]"

# Header names whose values never belong in a cassette.
_SENSITIVE_HEADER = re.compile(r"auth|key|token|secret|cookie|organization|project", re.I)
# Key-shaped strings, wherever they turn up (prompts, tool args, response bodies).
_KEY_SHAPED = re.compile(r"sk-[A-Za-z0-9_\-]{12,}|Bearer\s+[A-Za-z0-9._\-]{12,}")
# Response headers that describe the wire encoding rather than the content.
_HOP_HEADERS = {"content-length", "transfer-encoding", "connection", "content-encoding"}


def scrub_headers(headers: Any, drop_hop: bool = False) -> tuple[dict[str, str], list[str]]:
    """Return (headers safe to store, secret values seen in them)."""
    safe: dict[str, str] = {}
    secrets: list[str] = []
    for name, value in headers.items():
        name = name.lower()
        if drop_hop and name in _HOP_HEADERS:
            continue
        if _SENSITIVE_HEADER.search(name):
            for part in (value, value.split(" ", 1)[-1]):
                if len(part) >= 8 and part not in secrets:
                    secrets.append(part)
            value = SCRUBBED
        safe[name] = value
    return safe, secrets


def scrub(obj: Any, secrets: Iterable[str] = ()) -> Any:
    """Recursively replace known secret values and key-shaped strings."""
    if isinstance(obj, str):
        for secret in secrets:
            obj = obj.replace(secret, SCRUBBED)
        return _KEY_SHAPED.sub(SCRUBBED, obj)
    if isinstance(obj, dict):
        return {k: scrub(v, secrets) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [scrub(v, secrets) for v in obj]
    return obj


def jsonable(obj: Any) -> Any:
    """Coerce to plain JSON types; anything else becomes its repr()."""
    return json.loads(json.dumps(obj, default=repr))


def roundtrips(obj: Any) -> bool:
    """True if obj survives JSON unchanged, so a replay can hand back an equal value."""
    try:
        return json.loads(json.dumps(obj)) == obj
    except (TypeError, ValueError):
        return False


def digest(obj: Any) -> str:
    text = json.dumps(obj, sort_keys=True, separators=(",", ":"), default=repr)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def without(obj: Any, paths: Iterable[str]) -> Any:
    """Copy of obj with dotted paths (e.g. "body.metadata") removed."""
    paths = list(paths)
    if not paths:
        return obj
    obj = json.loads(json.dumps(obj, default=repr))
    for path in paths:
        node, parts = obj, path.split(".")
        for part in parts[:-1]:
            node = node.get(part) if isinstance(node, dict) else None
        if isinstance(node, dict):
            node.pop(parts[-1], None)
    return obj


_ABSENT = object()


def _flat(obj: Any, path: str = "") -> Iterator[tuple[str, Any]]:
    if isinstance(obj, dict) and obj:
        for key, value in obj.items():
            yield from _flat(value, f"{path}.{key}" if path else str(key))
    elif isinstance(obj, list) and obj:
        for i, value in enumerate(obj):
            yield from _flat(value, f"{path}[{i}]")
    else:
        yield path, obj


def _show(value: Any, start: int, width: int) -> str:
    if value is _ABSENT:
        return "<absent>"
    if not isinstance(value, str):
        text = json.dumps(value, default=repr)
        return text if len(text) <= width else text[:width] + "..."
    clip = value[start : start + width]
    return repr(("..." if start else "") + clip + ("..." if start + width < len(value) else ""))


def short_diff(old: Any, new: Any, limit: int = 4, width: int = 44) -> list[str]:
    """Human-sized description of how two JSON values differ, one line per changed leaf."""
    a, b = dict(_flat(old)), dict(_flat(new))
    lines = []
    for path in list(a) + [p for p in b if p not in a]:
        x, y = a.get(path, _ABSENT), b.get(path, _ABSENT)
        if x is y or (x is not _ABSENT and y is not _ABSENT and type(x) is type(y) and x == y):
            continue
        start = 0
        if isinstance(x, str) and isinstance(y, str):
            while start < min(len(x), len(y)) and x[start] == y[start]:
                start += 1
            start = max(0, start - 12)
        lines.append(f"{path or '<value>'}: {_show(x, start, width)} -> {_show(y, start, width)}")
    if len(lines) > limit:
        lines = lines[:limit] + [f"... and {len(lines) - limit} more change(s)"]
    return lines
