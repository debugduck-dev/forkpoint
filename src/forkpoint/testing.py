"""A scripted, in-process stand-in for the OpenAI / Anthropic HTTP APIs.

    fake = FakeLLM(lambda body: "hello", sdk="openai")
    client = fake.client()          # a real openai.OpenAI, wired to the fake instead of the network
    ...
    fake.calls                      # how many requests actually reached the "server"

Useful for trying forkpoint, and for testing agents, without a key or a bill. It speaks
just enough of the wire format for chat completions (OpenAI) and messages (Anthropic),
streaming included.
"""
from __future__ import annotations

import importlib
import json
from typing import Any, Callable


def http_module(sdk: str):
    """The httpx module the installed SDK is built on (`httpx2` on recent releases)."""
    base = importlib.import_module(f"{sdk}._base_client")
    return getattr(base, "httpx2", None) or base.httpx


def _sse(events: list) -> bytes:
    out = []
    for event in events:
        if isinstance(event, str):
            out.append(f"data: {event}\n\n")
        else:
            prefix = f"event: {event['type']}\n" if "object" not in event else ""
            out.append(f"{prefix}data: {json.dumps(event)}\n\n")
    return "".join(out).encode("utf-8")


class FakeLLM:
    def __init__(self, reply: Callable[[dict], str], sdk: str = "openai"):
        self.reply, self.sdk = reply, sdk
        self.calls = 0
        self.requests: list[dict] = []
        self._hx = http_module(sdk)

    def _handle(self, request):
        body = json.loads(request.content)
        self.calls += 1
        self.requests.append(body)
        text = self.reply(body)
        build = self._openai if self.sdk == "openai" else self._anthropic
        payload = build(body, text, f"fake-{self.calls}")
        if isinstance(payload, bytes):
            return self._hx.Response(200, headers={"content-type": "text/event-stream"}, content=payload)
        return self._hx.Response(200, json=payload)

    @staticmethod
    def _openai(body: dict, text: str, uid: str) -> Any:
        base = {"id": f"chatcmpl-{uid}", "created": 0, "model": body.get("model", "fake")}
        if not body.get("stream"):
            return {**base, "object": "chat.completion",
                    "choices": [{"index": 0, "finish_reason": "stop",
                                 "message": {"role": "assistant", "content": text}}],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}

        def chunk(delta, finish=None):
            return {**base, "object": "chat.completion.chunk",
                    "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}

        pieces = [chunk({"role": "assistant", "content": ""})]
        pieces += [chunk({"content": word}) for word in _words(text)]
        return _sse(pieces + [chunk({}, "stop"), "[DONE]"])

    @staticmethod
    def _anthropic(body: dict, text: str, uid: str) -> Any:
        message = {"id": f"msg_{uid}", "type": "message", "role": "assistant",
                   "model": body.get("model", "fake"), "stop_reason": "end_turn", "stop_sequence": None,
                   "content": [{"type": "text", "text": text}],
                   "usage": {"input_tokens": 1, "output_tokens": 1}}
        if not body.get("stream"):
            return message
        start = {**message, "content": [], "stop_reason": None}
        events = [{"type": "message_start", "message": start},
                  {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}]
        events += [{"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": word}}
                   for word in _words(text)]
        events += [{"type": "content_block_stop", "index": 0},
                   {"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                    "usage": {"output_tokens": 1}},
                   {"type": "message_stop"}]
        return _sse(events)

    def _sdk_client(self, cls_name: str, http_cls: str, api_key: str, **kwargs):
        sdk = importlib.import_module(self.sdk)
        http = getattr(self._hx, http_cls)(transport=self._hx.MockTransport(self._handle))
        return getattr(sdk, cls_name)(api_key=api_key, http_client=http, max_retries=0, **kwargs)

    def client(self, api_key: str = "sk-fake-key-not-real-0000", **kwargs):
        """A synchronous SDK client (openai.OpenAI / anthropic.Anthropic) backed by this fake."""
        name = "OpenAI" if self.sdk == "openai" else "Anthropic"
        return self._sdk_client(name, "Client", api_key, **kwargs)

    def async_client(self, api_key: str = "sk-fake-key-not-real-0000", **kwargs):
        """An async SDK client (openai.AsyncOpenAI / anthropic.AsyncAnthropic) backed by this fake."""
        name = "AsyncOpenAI" if self.sdk == "openai" else "AsyncAnthropic"
        return self._sdk_client(name, "AsyncClient", api_key, **kwargs)


def _words(text: str) -> list:
    words = text.split(" ")
    return [w + " " for w in words[:-1]] + words[-1:]
