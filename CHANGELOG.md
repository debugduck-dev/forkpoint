# Changelog

All notable changes to forkpoint are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and versions follow
[Semantic Versioning](https://semver.org/).

## [0.1.0] - 2026-12-07

First release.

### Added

- `forkpoint.session(path)` and `@forkpoint.replayable(path)`: record every OpenAI and
  Anthropic SDK call of a run to a local JSONL cassette, then replay it for $0 until the
  first request that differs from the recording and go live from that step.
- Sync, async, streaming and parallel calls (`asyncio.gather`, threads) are recorded and
  replayed.
- `@forkpoint.tool` records your own tool functions; `forkpoint.now()` and
  `forkpoint.uuid4()` are a recorded clock and id.
- `forkpoint.agent(name)` gives sub-agents their own step sequences.
- Session options `mode` (`auto`, `record`, `replay`, `strict`), `fork_from`, `update`,
  `ignore` and `quiet`, with `FORKPOINT_MODE`, `FORKPOINT_FORK_FROM` and `FORKPOINT_QUIET`
  as environment equivalents.
- `forkpoint export-test` turns a cassette into a standalone offline pytest;
  `forkpoint show` lists a cassette's steps; `forkpoint run` runs a script in a session.
- Credentials are scrubbed from cassettes: auth headers, and key-shaped strings in request
  bodies, tool arguments and responses.
- `forkpoint.testing.FakeLLM`, a scripted in-process stand-in for both APIs.
- `examples/demo.py` (no key needed) and `examples/real_check.py` (a checklist against the
  real APIs with your own key, against a local compatible server such as Ollama, or
  `--fake`).

### Verification

- 2026-12-07: `examples/real_check.py`, streaming included, passed through the `openai`
  3.65.0 and `anthropic` 2.17.0 SDKs against a local Ollama 0.40.21 server
  (`smollm2:135m`). forkpoint has not yet been run against OpenAI's or Anthropic's hosted
  APIs.

### Supported versions

- Python 3.11 to 3.15.
- `openai` 1.0 or newer and `anthropic` 0.30 or newer; both floors and the newest releases
  are tested in CI.

[0.1.0]: https://github.com/debugduck-dev/forkpoint/releases/tag/v0.1.0
