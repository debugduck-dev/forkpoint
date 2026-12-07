"""The recording/replaying session: cassette I/O, step matching and the fork decision."""
from __future__ import annotations

import contextlib
import contextvars
import datetime
import functools
import inspect
import json
import os
import sys
import sysconfig
import threading
import time
from pathlib import Path
from typing import Any, Iterator, Optional

from ._util import digest, jsonable, roundtrips, short_diff, without

FORMAT = 1
MODES = ("auto", "record", "replay", "strict")

_current: Optional["Session"] = None
_agent = contextvars.ContextVar("forkpoint_agent", default="main")

_PKG_DIR = os.path.normcase(os.path.dirname(os.path.abspath(__file__)))
_STDLIB_DIR = os.path.normcase(sysconfig.get_paths()["stdlib"])


class ForkpointMismatch(AssertionError):
    """Raised in strict mode when a call does not match the recording."""


_MISMATCH_HELP = """What to do next:
  - the change is intended: record the run again (mode="record" or FORKPOINT_MODE=record),
    then re-run `forkpoint export-test` if this is an exported test
  - the change is not intended: the diff above is the regression; fix the code
  - the field differs on every run (ids, timestamps): leave it out of matching with
    ignore=["body.some.field"], or use forkpoint.now() / forkpoint.uuid4()"""


def current() -> Optional["Session"]:
    return _current


@contextlib.contextmanager
def agent(name: str) -> Iterator[None]:
    """Give the calls made inside this block their own step sequence."""
    token = _agent.set(name)
    try:
        yield
    finally:
        _agent.reset(token)


def _call_site() -> str:
    """`file:function` of the innermost frame that is user code, not library code."""
    frame = sys._getframe(1)
    while frame is not None:
        filename = os.path.normcase(frame.f_code.co_filename)
        if not (
            filename.startswith("<")
            or filename.startswith(_PKG_DIR)
            or filename.startswith(_STDLIB_DIR)
            or "site-packages" in filename
            or "dist-packages" in filename
        ):
            code = frame.f_code
            return f"{Path(code.co_filename).stem}:{getattr(code, 'co_qualname', code.co_name)}"
        frame = frame.f_back
    return "-"


def load_cassette(path: Any) -> tuple[dict, list[dict], Optional[dict]]:
    """Read a cassette file. Returns (header, steps ordered by step number, result or None)."""
    header: dict = {}
    steps: list[dict] = []
    result = None
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            kind = row.get("type")
            if kind == "header":
                header = row
            elif kind == "step":
                steps.append(row)
            elif kind == "result":
                result = row
    if header.get("forkpoint", FORMAT) > FORMAT:
        raise ValueError(f"{path}: cassette format {header['forkpoint']} is newer than this forkpoint "
                         f"understands (format {FORMAT}); upgrade forkpoint or record the run again")
    steps.sort(key=lambda s: s["n"])
    return header, steps, result


class Call:
    """One in-flight step. `hit` is the recorded step being replayed, or None when live."""

    def __init__(self, session: "Session", n: int, key: str, kind: str, name: str,
                 request: Any, meta: Optional[dict], hit: Optional[dict]):
        self.session, self.n, self.key, self.kind, self.name = session, n, key, kind, name
        self.request, self.meta, self.hit = request, meta, hit
        self._t0 = time.perf_counter()

    def finish(self, response: dict) -> None:
        step = {"type": "step", "n": self.n, "key": self.key, "kind": self.kind, "name": self.name,
                "hash": digest(self.request), "request": self.request}
        if self.meta:
            step["meta"] = self.meta
        step["response"] = response
        step["ms"] = int((time.perf_counter() - self._t0) * 1000)
        self.session._emit(step)


class Session:
    """State of one run. Create it with `forkpoint.session(...)`.

    After the run: `replayed` and `live` count steps, `forked_at` is the step number where
    the run left the recording (None if it never did), `fork_reason`/`fork_diff` say why,
    and `unused` counts recorded steps that were never asked for.
    """

    def __init__(self, path: Any, mode: str = "auto", fork_from: Optional[int] = None,
                 update: bool = True, quiet: bool = False, ignore: Any = (),
                 entry: Optional[dict] = None):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        self.path = Path(path)
        self.strict = mode == "strict"
        exists = self.path.exists() and self.path.stat().st_size > 0
        if mode == "auto":
            mode = "replay" if exists else "record"
        elif mode == "strict":
            mode = "replay"
        if mode == "replay" and not exists:
            raise FileNotFoundError(
                f"no cassette to replay at {self.path}. Record one first: run once with "
                'mode="auto" (the default) or mode="record"; strict and replay modes never record')
        self.mode = mode
        self.fork_from, self.update, self.quiet, self.ignore = fork_from, update, quiet, tuple(ignore)
        self.entry = entry
        self.replayed = self.live = self.unused = 0
        self.forked_at: Optional[int] = None
        self.fork_reason: Optional[str] = None
        self.fork_diff: list[str] = []
        self._lock = threading.RLock()
        self._n = 0
        self._result: Optional[dict] = None
        self._buffer: list[dict] = []
        self._recorded: list[dict] = []
        self._groups: dict[str, list[dict]] = {}
        self._hashes: dict[int, str] = {}
        self._used: set[int] = set()
        self._fh = None
        self._mismatch: Optional[ForkpointMismatch] = None
        if mode == "record":
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._fh = open(self.path, "w", encoding="utf-8", newline="\n")
            self._write(self._fh, self._header())
        else:
            header, self._recorded, _ = load_cassette(self.path)
            self.entry = entry or header.get("entry")
            for step in self._recorded:
                self._groups.setdefault(step["key"], []).append(step)
                # Rehashed on load so `ignore` applies to recordings made without it.
                self._hashes[step["n"]] = digest(without(step["request"], self.ignore))

    # -- recording -----------------------------------------------------------------

    def _header(self) -> dict:
        from . import __version__
        header = {"type": "header", "forkpoint": FORMAT, "version": __version__,
                  "created": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")}
        if self.entry:
            header["entry"] = self.entry
        return header

    @staticmethod
    def _write(fh: Any, row: dict) -> None:
        fh.write(json.dumps(row, default=repr) + "\n")
        fh.flush()

    def _emit(self, step: dict) -> None:
        with self._lock:
            if self._fh is not None:
                self._write(self._fh, step)  # written as it happens, so a crashed run is still replayable
            else:
                self._buffer.append(step)

    def set_result(self, value: Any) -> None:
        """Record the run's final result; exported tests assert on it."""
        self._result = {"type": "result", **({"value": value} if roundtrips(value) else {"repr": repr(value)})}

    def _set_error(self, exc: BaseException) -> None:
        if self._result is None:
            self._result = {"type": "result", "error": {"type": type(exc).__name__, "message": str(exc)}}

    # -- matching ------------------------------------------------------------------

    def begin(self, kind: str, name: str, request: Any, meta: Optional[dict] = None) -> Call:
        """Start a step. If the returned call has a `hit`, serve that instead of going live."""
        key = f"{_agent.get()}|{_call_site()}|{kind}:{name}"
        with self._lock:
            if self._mismatch is not None:  # an SDK retrying the call must not move the step count
                raise self._mismatch
            self._n += 1
            n = self._n
            hit = None
            if self.mode == "replay" and self.forked_at is None:
                hit = self._match(key, request, n)
            if hit is None:
                self.live += 1
                status = "recorded" if self.mode == "record" else "live"
            else:
                self.replayed += 1
                self._emit({**hit, "n": n})
                reexec = hit["response"].get("replayable") is False
                status = "re-executed (result is not JSON)" if reexec else "replayed, $0"
            self._say(f"step {n:>2}  {kind:<4} {name:<40} {status}")
        return Call(self, n, key, kind, name, request, meta, hit)

    def _match(self, key: str, request: Any, n: int) -> Optional[dict]:
        wanted = digest(without(request, self.ignore))
        unused = [s for s in self._groups.get(key, ()) if s["n"] not in self._used]
        # Same-key calls may arrive in any order (parallel tasks), so match on content
        # within the sequence rather than on position.
        hit = next((s for s in unused if self._hashes[s["n"]] == wanted), None)
        if hit is not None and (self.fork_from is None or hit["n"] < self.fork_from):
            self._used.add(hit["n"])
            return hit
        if hit is not None:
            recorded, reason, diff = hit["n"], f"fork_from={self.fork_from}", []
        elif unused:
            recorded, reason = unused[0]["n"], "request changed"
            diff = short_diff(without(unused[0]["request"], self.ignore), without(request, self.ignore))
            diff = diff or ["(values differ only in type or number formatting)"]
        else:
            recorded, reason, diff = None, "call is not in the recording", [f"key: {key}"]
        where = f" (recorded step {recorded})" if recorded not in (None, n) else ""
        if self.strict:
            self._mismatch = ForkpointMismatch(
                "\n  ".join([f"step {n}{where}: {reason}"] + diff) + "\n" + _MISMATCH_HELP)
            raise self._mismatch
        self.forked_at, self.fork_reason, self.fork_diff = n, reason, diff
        self._say(f"step {n:>2}  FORK{where}: {reason} - live from here")
        for line in diff:
            self._say(f"           {line}")
        return None

    # -- finishing -----------------------------------------------------------------

    def close(self) -> None:
        if self.mode == "record":
            if self._result is not None:
                self._write(self._fh, self._result)
            self._fh.close()
            self._say(f"recorded {self._n} step(s) -> {self.path}")
            return
        self.unused = len(self._recorded) - len(self._used)
        saved = ""
        if self.forked_at is not None and self.update:
            previous = self.path.with_name(f"{self.path.stem}.prev{self.path.suffix}")
            os.replace(self.path, previous)
            with open(self.path, "w", encoding="utf-8", newline="\n") as fh:
                self._write(fh, self._header())
                for step in sorted(self._buffer, key=lambda s: s["n"]):
                    self._write(fh, step)
                if self._result is not None:
                    self._write(fh, self._result)
            saved = f"; cassette updated (old run kept as {previous.name})"
        fork = f", forked at step {self.forked_at}" if self.forked_at is not None else ", no fork"
        self._say(f"{self.replayed} step(s) replayed for $0, {self.live} live{fork}{saved}")

    def _say(self, text: str) -> None:
        if not self.quiet:
            print(f"[forkpoint] {text}", file=sys.stderr, flush=True)


@contextlib.contextmanager
def session(path: Any, *, mode: Optional[str] = None, fork_from: Optional[int] = None,
            update: bool = True, quiet: Optional[bool] = None, ignore: Any = (),
            entry: Optional[dict] = None) -> Iterator[Session]:
    """Record the block to `path`, or replay it from there until a request changes.

    mode       "auto" (default): record if the cassette is missing, else replay until the
               first changed request and go live from there. "record": always re-record.
               "replay": same as auto but the cassette must exist. "strict": never go
               live; a mismatch raises ForkpointMismatch.
    fork_from  go live from recorded step N even if nothing changed.
    update     after a forked run, replace the cassette with the new run (old one is kept
               next to it as `<name>.prev.jsonl`).
    ignore     dotted request paths to leave out of matching, e.g. "body.metadata".

    `mode` and `fork_from` fall back to the FORKPOINT_MODE / FORKPOINT_FORK_FROM
    environment variables, `quiet` to FORKPOINT_QUIET.
    """
    global _current
    if _current is not None:
        raise RuntimeError("forkpoint: a session is already active in this process. Sessions do not "
                           "nest: close the outer one first, or use forkpoint.agent(name) inside it "
                           "to give a sub-agent its own step sequence")
    from ._patch import install

    install()
    if mode is None:
        mode = os.environ.get("FORKPOINT_MODE", "auto")
    if fork_from is None and os.environ.get("FORKPOINT_FORK_FROM"):
        fork_from = int(os.environ["FORKPOINT_FORK_FROM"])
    if quiet is None:
        quiet = os.environ.get("FORKPOINT_QUIET", "") not in ("", "0")
    run = Session(path, mode, fork_from, update, quiet, ignore, entry)
    _current = run
    try:
        yield run
    except BaseException as exc:
        run._set_error(exc)
        raise
    finally:
        _current = None
        run.close()


def replayable(path: Any, **options: Any):
    """Decorator: run the function inside `session(path, **options)`.

    Also records which function it was, its arguments and its return value, which is what
    `forkpoint export-test` needs to turn the cassette into a test.
    """

    def decorate(fn):
        def entry_for(args, kwargs):
            source = inspect.getsourcefile(fn)
            try:  # relative to the cassette, so no absolute local paths end up in the file
                source = os.path.relpath(source, Path(path).resolve().parent).replace(os.sep, "/")
            except (TypeError, ValueError):
                source = None
            return {"module": fn.__module__, "qualname": fn.__qualname__, "file": source,
                    "args": jsonable(args), "kwargs": jsonable(kwargs),
                    "args_exact": roundtrips(list(args)) and roundtrips(kwargs)}

        if inspect.iscoroutinefunction(fn):
            @functools.wraps(fn)
            async def wrapper(*args, **kwargs):
                if _current is not None:
                    return await fn(*args, **kwargs)
                with session(path, entry=entry_for(args, kwargs), **options) as run:
                    result = await fn(*args, **kwargs)
                    run.set_result(result)
                    return result
        else:
            @functools.wraps(fn)
            def wrapper(*args, **kwargs):
                if _current is not None:
                    return fn(*args, **kwargs)
                with session(path, entry=entry_for(args, kwargs), **options) as run:
                    result = fn(*args, **kwargs)
                    run.set_result(result)
                    return result
        return wrapper

    return decorate
