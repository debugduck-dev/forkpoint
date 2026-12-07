"""Hooks the OpenAI and Anthropic SDKs at the point where they hand a request to HTTP.

Both SDKs funnel every call (sync, async, streaming, raw-response helpers) through
`<Sync|Async>APIClient.request`, which calls `self._client.send(...)` on an httpx client.
We wrap that `send`, so replayed calls get a real httpx response built from the cassette
and everything above it (parsing, stream helpers, retries) runs unchanged.
"""
from __future__ import annotations

import base64
import datetime
import functools
import hashlib
import importlib
import json
import sys
from typing import Any

from . import _session
from ._util import scrub, scrub_headers

_tee_types: dict[str, tuple[type, type]] = {}


def install() -> None:
    """Patch whichever of the two SDKs is installed. Safe to call repeatedly."""
    for sdk in ("openai", "anthropic"):
        try:
            base = importlib.import_module(f"{sdk}._base_client")
        except Exception:
            continue
        for cls_name, is_async in (("SyncAPIClient", False), ("AsyncAPIClient", True)):
            cls = getattr(base, cls_name, None)
            if cls is not None and "_forkpoint_patched" not in cls.__dict__:
                _patch_request(cls, sdk, is_async)


def _patch_request(cls: type, sdk: str, is_async: bool) -> None:
    original = cls.request

    def wrap_send(self):
        http = self._client
        if not getattr(http, "_forkpoint_wrapped", False):
            http.send = (_async_send if is_async else _sync_send)(http.send, sdk)
            http._forkpoint_wrapped = True

    if is_async:
        @functools.wraps(original)
        async def request(self, *args, **kwargs):
            wrap_send(self)
            try:
                return await original(self, *args, **kwargs)
            except Exception as exc:
                _unwrap_mismatch(exc)
                raise
    else:
        @functools.wraps(original)
        def request(self, *args, **kwargs):
            wrap_send(self)
            try:
                return original(self, *args, **kwargs)
            except Exception as exc:
                _unwrap_mismatch(exc)
                raise

    cls.request = request
    cls._forkpoint_patched = True


def _unwrap_mismatch(exc: BaseException) -> None:
    """Older SDK releases catch every exception from `send` and re-raise it as their own
    connection error; a strict-mode mismatch must reach the caller as itself."""
    cause = exc.__cause__
    if isinstance(cause, _session.ForkpointMismatch) and not isinstance(exc, _session.ForkpointMismatch):
        raise cause from None


def _sync_send(send, sdk):
    def wrapper(request, **kwargs):
        run = _session.current()
        if run is None:
            return send(request, **kwargs)
        call = _begin(run, sdk, request)
        if call.hit is not None:
            return _replay(call.hit["response"], request)
        response = send(request, **kwargs)
        _capture(response, call, is_async=False)
        return response

    return wrapper


def _async_send(send, sdk):
    async def wrapper(request, **kwargs):
        run = _session.current()
        if run is None:
            return await send(request, **kwargs)
        call = _begin(run, sdk, request)
        if call.hit is not None:
            return _replay(call.hit["response"], request)
        response = await send(request, **kwargs)
        _capture(response, call, is_async=True)
        return response

    return wrapper


def _begin(run, sdk: str, request) -> Any:
    headers, secrets = scrub_headers(request.headers)
    try:
        raw = request.content
    except Exception:  # streamed upload: the body is not in memory
        body: Any = {"unreadable": True}
    else:
        try:
            body = json.loads(raw) if raw else None
        except ValueError:
            body = {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
    payload = {"method": request.method, "path": request.url.path, "body": scrub(body, secrets)}
    call = run.begin("llm", f"{sdk} {request.method} {request.url.path}", payload,
                     meta={"url": str(request.url), "headers": headers})
    call.secrets = secrets
    if call.hit is None:
        # Ask for an uncompressed body so the cassette stays readable.
        request.headers["accept-encoding"] = "identity"
    return call


def _capture(response, call, is_async: bool) -> None:
    if response.is_stream_consumed:  # non-streaming send: httpx already read (and decoded) it
        call.finish(_pack(response, response.content, call.secrets, encoded=False))
        return
    hx = sys.modules[type(response).__module__.partition(".")[0]]
    encoded = response.headers.get("content-encoding", "identity").lower() not in ("", "identity")
    done = lambda data: call.finish(_pack(response, data, call.secrets, encoded))  # noqa: E731
    response.stream = _tee(hx)[is_async](response.stream, done)


def _tee(hx) -> tuple[type, type]:
    """Byte-stream wrappers that pass chunks through and report the whole body at the end."""
    if hx.__name__ not in _tee_types:

        class _Base:
            def __init__(self, inner, done):
                self._inner, self._done, self._chunks = inner, done, []

            def _finish(self):
                if self._done is not None:
                    done, self._done = self._done, None
                    done(b"".join(self._chunks))

        class SyncTee(_Base, hx.SyncByteStream):
            def __iter__(self):
                for chunk in self._inner:
                    self._chunks.append(chunk)
                    yield chunk
                self._finish()

            def close(self):
                self._inner.close()
                self._finish()

        class AsyncTee(_Base, hx.AsyncByteStream):
            async def __aiter__(self):
                async for chunk in self._inner:
                    self._chunks.append(chunk)
                    yield chunk
                self._finish()

            async def aclose(self):
                await self._inner.aclose()
                self._finish()

        _tee_types[hx.__name__] = (SyncTee, AsyncTee)
    return _tee_types[hx.__name__]


def _pack(response, data: bytes, secrets, encoded: bool) -> dict:
    headers, _ = scrub_headers(response.headers, drop_hop=True)
    packed: dict = {"status": response.status_code, "headers": headers}
    if encoded:  # server compressed it anyway: keep the bytes and the header that explains them
        packed["headers"]["content-encoding"] = response.headers["content-encoding"]
        packed["b64"] = base64.b64encode(data).decode("ascii")
        return packed
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        packed["b64"] = base64.b64encode(data).decode("ascii")
        return packed
    if "json" in response.headers.get("content-type", ""):
        try:
            packed["json"] = scrub(json.loads(text), secrets)
            return packed
        except ValueError:
            pass
    packed["text"] = scrub(text, secrets)  # server-sent events land here
    return packed


def _replay(recorded: dict, request):
    hx = sys.modules[type(request).__module__.partition(".")[0]]
    if "json" in recorded:
        data = json.dumps(recorded["json"]).encode("utf-8")
    elif "text" in recorded:
        data = recorded["text"].encode("utf-8")
    else:
        data = base64.b64decode(recorded["b64"])
    response = hx.Response(recorded["status"], headers=recorded["headers"], content=data, request=request)
    response.elapsed = datetime.timedelta(0)
    return response
