# forkpoint

Record an AI agent run. Re-run it and every step is served from the recording for $0, up
to the first step whose request changed. From there the run goes live. Any recording can
also be exported as an offline pytest.

```
pip install forkpoint
```

You fix a bug at step 7 of a 10-step agent. Normally you pay for steps 1-6 again, and wait
for them, just to reach the step you changed. With forkpoint:

```
[forkpoint] step  1  llm  openai POST /v1/chat/completions         replayed, $0
[forkpoint] step  2  tool search_flights                           replayed, $0
[forkpoint] step  3  llm  openai POST /v1/chat/completions         replayed, $0
[forkpoint] step  4  tool search_hotels                            replayed, $0
[forkpoint] step  5  llm  openai POST /v1/chat/completions         replayed, $0
[forkpoint] step  6  tool get_fx_rate                              replayed, $0
[forkpoint] step  7  FORK: request changed - live from here
[forkpoint]            kwargs.nights: 1 -> 3
[forkpoint] step  7  tool compute_budget                           live
[forkpoint] step  8  llm  openai POST /v1/chat/completions         live
[forkpoint] step  9  tool check_limit                              live
[forkpoint] step 10  llm  openai POST /v1/chat/completions         live
[forkpoint] 6 step(s) replayed for $0, 4 live, forked at step 7
```

## 30-second quickstart

```python
import forkpoint
from openai import OpenAI          # or anthropic; sync, async and streaming all work

@forkpoint.tool                    # optional: record your own tool functions too
def search(query): ...

@forkpoint.replayable("runs/agent.jsonl")
def agent(question):
    client = OpenAI()
    ...                            # your agent, unchanged
    return answer

agent("why is the sky blue?")      # 1st run: recorded to runs/agent.jsonl
agent("why is the sky blue?")      # 2nd run: replayed for $0 until a request differs, then live
```

No code changes at all is also an option: `forkpoint run my_agent.py` runs a script inside
a session (cassette: `my_agent.forkpoint.jsonl`).

Turn a recording into a regression test that needs no network and no key:

```
forkpoint export-test runs/agent.jsonl      # writes test_agent_replay.py
pytest test_agent_replay.py
```

The test embeds the cassette, calls your function with the recorded arguments, fails if
any call no longer matches the recording, and asserts the recorded return value.

### Try the demo (no API key needed)

```
git clone <this repo> && cd forkpoint && pip install -e ".[dev]"
python examples/demo.py            # replays the committed, buggy 10-step run: all $0
python examples/demo.py --fixed    # bug at step 7 fixed: steps 1-6 replayed, 7-10 live
```

The sample cassette was recorded against a scripted fake model (`forkpoint.testing.FakeLLM`)
that speaks the OpenAI wire format, and the demo's "live" steps go to that same fake, so
nothing here costs money. `FakeLLM` is also handy for testing your own agents.

## How it works

- **Recording.** forkpoint wraps the HTTP `send` underneath the OpenAI and Anthropic SDK
  clients, so parsing, streaming helpers and retries above it run unchanged. Each call
  becomes one line in a local JSONL cassette. `Authorization`, `x-api-key`, cookies and
  similar headers are replaced with `[scrubbed]`, and key-shaped strings (`sk-...`,
  `Bearer ...`) are scrubbed from bodies and tool arguments.
- **Matching.** Steps are keyed by agent + call site + kind (`llm` endpoint or tool name),
  not by one global counter. Within a key, a call matches any not-yet-used recorded step
  with the same request, so parallel calls (`asyncio.gather`, threads) replay correctly
  whatever order they arrive in. Use `with forkpoint.agent("researcher"):` to give
  sub-agents their own sequences.
- **Forking.** The first call with no matching recorded step is the fork point. forkpoint
  prints which step and a short diff, and every call after it is live. A forked run
  replaces the cassette; the previous one is kept as `<name>.prev.jsonl`.

```python
with forkpoint.session("run.jsonl", fork_from=5):   # go live from step 5 even if nothing changed
    ...
```

| `session(...)` option | |
|---|---|
| `mode` | `"auto"` (default), `"record"`, `"replay"`, or `"strict"`: never go live, raise `ForkpointMismatch` |
| `fork_from=N` | go live from recorded step N |
| `update=False` | keep the cassette as it is after a forked run |
| `ignore=["body.user"]` | request fields to leave out of matching |
| `quiet=True` | no step log on stderr |

`FORKPOINT_MODE`, `FORKPOINT_FORK_FROM` and `FORKPOINT_QUIET` set the same things from the
environment. `forkpoint show run.jsonl` lists a cassette's steps. `forkpoint.now()` and
`forkpoint.uuid4()` are a recorded clock and id, for when those end up in your prompts.

## How it differs

| | Fork point | Replays | Recordings live | Test export |
|---|---|---|---|---|
| **forkpoint** | automatic, first changed request | LLM + tool calls, streaming, parallel | local JSONL files | offline pytest |
| Laminar | automatic, first cache miss | LLM calls only | their servers | no |
| agent-rewind | a step you pick by hand | LLM calls | local | no |
| CopilotKit aimock | none, replay only | LLM calls | local | no |
| LangGraph / CrewAI / ADK checkpoints | a checkpoint you pick | nothing: everything after the checkpoint runs live | framework store | no |

## Limits

- **A change is only seen if it changes a request.** Edit the body of a `@forkpoint.tool`
  function and its arguments are still the same, so the old result is replayed. Bump
  `@forkpoint.tool(version=2)` to force the fork, or use `fork_from`.
- **Anything unrecorded must be deterministic** up to the fork: timestamps, random ids or
  unordered data in a prompt change the request and fork early. Use `forkpoint.now()` /
  `forkpoint.uuid4()`, or `ignore=`.
- Tool results are replayed only when they are plain JSON. Other results (tuples, objects)
  are not replayed: the function runs again. Tool exceptions are replayed as the same
  built-in exception type, or `ReplayedToolError` for custom types.
- Only calls made through the official `openai` and `anthropic` Python SDKs are captured.
  Other providers, raw `httpx`/`requests` calls and SDK file uploads are not. Wrap those in
  `@forkpoint.tool`.
- After the fork everything is live, including steps that would still have matched.
- A stream you abandon without closing is not recorded. One session per process at a time.
- Developed and tested against `openai` 3.65 and `anthropic` 2.17. The hook relies on the
  SDKs' internal `_base_client` request path, which older or future releases may not share.
- Cassettes contain your prompts and model outputs in plain text. Scrubbing covers
  credentials, not personal data in the content: review before committing one.

## Development

```
pip install -e ".[dev]"
pytest          # fully offline
```

MIT licensed.
