# Contributing

Bug reports and small, focused pull requests are welcome. For anything larger, open an
issue first so we can agree on the shape before you spend time on it.

## Setup

```
git clone https://github.com/debugduck-dev/forkpoint && cd forkpoint
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest
```

The suite is fully offline: the SDKs are real, the HTTP transport under them is
`forkpoint.testing.FakeLLM`. No API key is needed, and tests must never need one.

## What a change needs

- A test that fails without it. Most tests live in `tests/test_forkpoint.py`.
- Behaviour that holds on both SDKs. The hook sits on an internal request path, so CI runs
  the suite on the oldest SDK versions `pyproject.toml` declares as well as the newest. To
  try the floors locally: `uv pip install --resolution lowest-direct -e ".[dev]"`.
- If you raise an SDK floor, change it in `pyproject.toml` only; the `oldest-sdks` CI job
  reads it from there. Mention it in `CHANGELOG.md`.
- A `CHANGELOG.md` entry for anything a user would notice.
- If the output of `examples/demo.py --fixed` changes, regenerate the README image:
  `pip install -e ".[dev,docs]" && python examples/make_demo_svg.py`.

## Keys and cassettes

- Never commit an API key or a `.env` file, and never paste a key into an issue.
- Cassettes contain prompts and model outputs in plain text. The only one in this repo is
  `examples/cassettes/trip_broken.jsonl`, recorded against the fake model. Do not add
  cassettes from real runs.
- `python examples/real_check.py` checks forkpoint against the real APIs with your own key.
  It records into a temporary directory and deletes it afterwards. `--fake` runs the same
  checklist with no key.

## Releasing (maintainers)

1. Set the version in `src/forkpoint/__init__.py` and date the `CHANGELOG.md` entry.
2. Publish a GitHub release tagged `v<version>`. `.github/workflows/release.yml` builds
   and uploads to PyPI through Trusted Publishing; no token is involved.
