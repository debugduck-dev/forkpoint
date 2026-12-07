# forkpoint

[![CI](https://github.com/debugduck-dev/forkpoint/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/debugduck-dev/forkpoint/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13%20%7C%203.14%20%7C%203.15-blue.svg)](pyproject.toml)

Record an AI agent run. Re-run it and every step is served from the recording for $0, up
to the first step whose request changed. From there the run goes live. Any recording can
also be exported as an offline pytest. Install it from GitHub for now;
`pip install forkpoint` will work once it is on PyPI.

```
pip install git+https://github.com/debugduck-dev/forkpoint
```

You fix a bug at step 7 of a 10-step agent. Normally you pay for steps 1-6 again, and wait
for them, just to reach the step you changed. With forkpoint (`python examples/demo.py --fixed`):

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
a session (cassette: `my_agent.forkpoint.jsonl`). Any recording also becomes a regression
test that needs no network and no key. It embeds the cassette, calls your function with the
recorded arguments, fails if any call no longer matches, and asserts the recorded return value:

```
forkpoint export-test runs/agent.jsonl      # writes test_agent_replay.py
pytest test_agent_replay.py
```

### Try the demo (no API key needed)

```
git clone https://github.com/debugduck-dev/forkpoint && cd forkpoint && pip install -e ".[dev]"
python examples/demo.py            # replays the committed, buggy 10-step run: all $0
python examples/demo.py --fixed    # bug at step 7 fixed: steps 1-6 replayed, 7-10 live
```

The demo runs on `forkpoint.testing.FakeLLM`, a scripted fake also handy for testing agents.

## How it works

forkpoint wraps the HTTP `send` underneath the OpenAI and Anthropic SDK clients, so parsing,
streaming helpers and retries above it run unchanged, and saves each call as one line of a
local JSONL cassette. `Authorization`, `x-api-key`, cookies and similar headers become
`[scrubbed]`, as do key-shaped strings (`sk-...`, `Bearer ...`) in bodies and tool arguments.

1. Every LLM request and `@forkpoint.tool` call is a **step**, identified by its agent name
   (`with forkpoint.agent("researcher"):` gives a sub-agent its own), the function in your
   code that made the call, and what was called (the API endpoint or the tool name).
2. A step is served from the recording when an unused recorded step with the same identity
   has **exactly the same request**: the same JSON body for an LLM call, the same arguments
   for a tool. Headers are not compared and `ignore=` fields are left out. Matching is by
   content, not position, so parallel calls (`asyncio.gather`, threads) replay in any order.
3. The **first** call with no such match is the fork point. forkpoint prints the step number
   and a short diff of what changed (`kwargs.nights: 1 -> 3`), and from then on every call is
   live, including ones that would still have matched: their inputs may depend on the change.
4. A forked run becomes the new recording; the previous one is kept as `<name>.prev.jsonl`.

| `with session(...)` / `@replayable(...)` option | |
|---|---|
| `mode` | `"auto"` (default), `"record"`, `"replay"`, or `"strict"`: never go live, raise `ForkpointMismatch` |
| `fork_from=N` | go live from recorded step N, even if nothing changed |
| `update=False` | keep the cassette as it is after a forked run |
| `ignore=["body.user"]` | request fields to leave out of matching |
| `quiet=True` | no step log on stderr |

`FORKPOINT_MODE`, `FORKPOINT_FORK_FROM` and `FORKPOINT_QUIET` set the same things from the
environment. `forkpoint show run.jsonl` lists a cassette's steps.

## How it differs (as of December 2026)

| | Fork point | Replays | Recordings live | Test export |
|---|---|---|---|---|
| **forkpoint** | automatic, first changed request | LLM + tool calls, streaming, parallel | local JSONL files | offline pytest |
| Laminar | automatic, first cache miss | LLM calls only | their servers | no |
| agent-rewind | a step you pick by hand | LLM calls | local | no |
| CopilotKit aimock | none, replay only | LLM calls | local | no |
| LangGraph / CrewAI / ADK checkpoints | a checkpoint you pick | nothing: everything after the checkpoint runs live | framework store | no |

## Known limits

- **A change is only seen if it changes a request.** Edit the body of a `@forkpoint.tool`
  function and its arguments are still the same, so the old result is replayed. Bump
  `@forkpoint.tool(version=2)` to force the fork, or use `fork_from`.
- **Anything unrecorded must be deterministic** up to the fork: timestamps, random ids or
  unordered data in a prompt change the request and fork early. Use `ignore=`, or the
  recorded clock and id `forkpoint.now()` / `forkpoint.uuid4()`.
- Only plain-JSON tool results are replayed; for others (tuples, objects) the function runs
  again. Tool exceptions replay as the same built-in type, or `ReplayedToolError` if custom.
- Only calls through the official `openai` and `anthropic` Python SDKs are captured, not other
  providers, raw `httpx`/`requests` calls or SDK file uploads: wrap those in `@forkpoint.tool`.
- A stream you abandon without closing is not recorded. One session per process at a time.
- The hook relies on the SDKs' internal `_base_client` request path. CI tests the oldest
  supported releases (`openai` 1.0, `anthropic` 0.30) and, weekly, the newest, so upstream
  changes show up there first, but a future SDK release can still break recording.
- **Not yet run against OpenAI's or Anthropic's hosted APIs.** It has been checked end to end
  through the real SDKs over real HTTP against a local compatible server (Ollama 0.40.21,
  `smollm2:135m`) on 2026-12-07: the OpenAI SDK 3.65.0, and the Anthropic SDK 2.17.0 against
  Ollama's Anthropic-compatible endpoint, with sync and streamed calls. CI is fully offline.
- Cassettes contain your prompts and model outputs in plain text. Scrubbing covers
  credentials, not personal data in the content: review before committing one.

### Check it yourself for free

`examples/real_check.py` records, replays and forks a short run, then checks the cassettes
for your key. With [Ollama](https://ollama.com) running, no account or paid key is needed
(bash; in PowerShell set the two variables with `$env:NAME="..."`):

```
ollama pull smollm2:135m
OPENAI_BASE_URL=http://localhost:11434/v1 OPENAI_API_KEY=sk-local-not-a-real-key   python examples/real_check.py --openai-model smollm2:135m
```

For the Anthropic SDK, set `ANTHROPIC_BASE_URL=http://localhost:11434` and `ANTHROPIC_API_KEY`
the same way and pass `--anthropic-model smollm2:135m`. Without the base URLs the script
calls the hosted APIs with your own keys, for a fraction of a cent.

## Development

```
pip install -e ".[dev]"
pytest                                 # fully offline
python examples/real_check.py --fake   # the real-API checklist, on a fake transport
```

See [CONTRIBUTING.md](CONTRIBUTING.md) and [CHANGELOG.md](CHANGELOG.md). MIT licensed.
