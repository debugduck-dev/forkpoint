"""`@forkpoint.tool`: record and replay your own tool functions."""
from __future__ import annotations

import builtins
import functools
import inspect
import time as _time
import uuid as _uuid
from typing import Any, Callable, Optional

from . import _session
from ._util import jsonable, roundtrips, scrub


class ReplayedToolError(RuntimeError):
    """A recorded tool exception whose original type could not be rebuilt."""


def tool(fn: Optional[Callable] = None, *, name: Optional[str] = None, version: Any = None):
    """Record this function's calls; on replay return the recorded result without running it.

    A call is replayed while its arguments match the recording. Editing the function body
    does not change its arguments, so bump `version` to force a fork after such an edit.
    Results that are not plain JSON are never replayed: the function simply runs again.
    """

    def decorate(f: Callable) -> Callable:
        tool_name = name or f.__name__

        def begin(args, kwargs):
            run = _session.current()
            if run is None:
                return None
            request = {"args": scrub(jsonable(args)), "kwargs": scrub(jsonable(kwargs))}
            if version is not None:
                request["version"] = version
            return run.begin("tool", tool_name, request)

        def replayed(call) -> bool:
            return call is not None and call.hit is not None and call.hit["response"].get("replayable", True)

        def served(call):
            response = call.hit["response"]
            if "error" in response:
                error = response["error"]
                cls = getattr(builtins, error["type"], None)
                if not (isinstance(cls, type) and issubclass(cls, Exception)):
                    cls = ReplayedToolError
                try:
                    exc = cls(error["message"])
                except TypeError:
                    exc = ReplayedToolError(f"{error['type']}: {error['message']}")
                raise exc
            return response["result"]

        def record(call, result=None, error=None):
            if call is None or call.hit is not None:
                return
            if error is not None:
                call.finish({"error": {"type": type(error).__name__, "message": str(error)}})
            elif roundtrips(result):
                call.finish({"result": scrub(result)})
            else:
                call.finish({"replayable": False, "repr": repr(result)})

        if inspect.iscoroutinefunction(f):
            @functools.wraps(f)
            async def wrapper(*args, **kwargs):
                call = begin(args, kwargs)
                if replayed(call):
                    return served(call)
                try:
                    result = await f(*args, **kwargs)
                except Exception as exc:
                    record(call, error=exc)
                    raise
                record(call, result)
                return result
        else:
            @functools.wraps(f)
            def wrapper(*args, **kwargs):
                call = begin(args, kwargs)
                if replayed(call):
                    return served(call)
                try:
                    result = f(*args, **kwargs)
                except Exception as exc:
                    record(call, error=exc)
                    raise
                record(call, result)
                return result
        return wrapper

    return decorate(fn) if fn is not None else decorate


@tool(name="time.now")
def now() -> float:
    """time.time(), recorded: a replay sees the same clock as the original run."""
    return _time.time()


@tool(name="uuid4")
def uuid4() -> str:
    """str(uuid.uuid4()), recorded: a replay sees the same id as the original run."""
    return str(_uuid.uuid4())
