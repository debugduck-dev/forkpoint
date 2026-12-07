"""Check forkpoint against the real OpenAI / Anthropic APIs. Costs a fraction of a cent.

    python examples/real_check.py          uses OPENAI_API_KEY and/or ANTHROPIC_API_KEY,
                                           whichever is set
    python examples/real_check.py --fake   same checks on a scripted fake model: no key, $0

For each provider it records a 4-step run (LLM, tool, LLM, LLM) into a temporary directory
outside this repo (step 4 is a streamed call), then:

  1. replays it and checks that nothing reached the network,
  2. changes the request of step 3 and checks that the run forks exactly there,
  3. checks that the cassettes contain neither the API key nor an unscrubbed auth header.

OPENAI_BASE_URL / ANTHROPIC_BASE_URL point it at a compatible server instead, such as a local
Ollama (see the README).

Run it in your own terminal. Your key is read from the environment by the SDK and is never
printed, written to disk or passed anywhere else.
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import forkpoint
from forkpoint.testing import FakeLLM, http_module

REPO = Path(__file__).resolve().parent.parent
FAKE_KEY = "sk-fake-real-check-0123456789abcdef"
MAX_TOKENS = 16

# Cheapest general model per provider when this was written; override with --openai-model /
# --anthropic-model. Prices are USD per million tokens (input, output) and only feed the
# rough cost line.
PROVIDERS = {
    "openai": {"env": "OPENAI_API_KEY", "model": "gpt-4o-mini", "price": (0.15, 0.60)},
    "anthropic": {"env": "ANTHROPIC_API_KEY", "model": "claude-haiku-5-5", "price": (0.10, 0.50)},
}
AUTH_HEADERS = ("authorization", "x-api-key", "api-key", "cookie")


@forkpoint.tool
def count_words(text):
    return len(text.split())


class Probe:
    """One provider under test: a real SDK client plus a count of requests that left it."""

    def __init__(self, sdk: str, model: str, fake: bool):
        self.sdk, self.model = sdk, model
        self.live_calls = 0
        self.tokens = [0, 0]  # input, output: live calls only
        hx = http_module(sdk)
        options = {"event_hooks": {"request": [self._on_request]}}
        if fake:
            self.key = FAKE_KEY
            options["transport"] = hx.MockTransport(FakeLLM(lambda body: "ok", sdk)._handle)
        else:
            self.key = os.environ[PROVIDERS[sdk]["env"]]
        module = importlib.import_module(sdk)
        cls = module.OpenAI if sdk == "openai" else module.Anthropic
        # The hook fires only for requests that really go out: replayed steps never get that far.
        self.client = cls(api_key=self.key, http_client=hx.Client(timeout=60, **options), max_retries=0)

    def _on_request(self, request) -> None:
        self.live_calls += 1

    def ask(self, prompt: str, stream: bool = False) -> str:
        before = self.live_calls
        messages = [{"role": "user", "content": prompt}]
        if self.sdk == "openai":
            # extra_body: `max_completion_tokens` is what OpenAI's current models expect,
            # `max_tokens` what compatible servers read, and OpenAI rejects both together.
            # Older SDK releases also have no keyword argument for the newer names.
            cap = "max_tokens" if os.environ.get("OPENAI_BASE_URL") else "max_completion_tokens"
            extra = {cap: MAX_TOKENS}
            if stream:
                extra["stream_options"] = {"include_usage": True}
            reply = self.client.chat.completions.create(
                model=self.model, messages=messages, stream=stream, extra_body=extra)
            if stream:
                text, used = "", (0, 0)
                for chunk in reply:
                    if chunk.choices:
                        text += chunk.choices[0].delta.content or ""
                    usage = getattr(chunk, "usage", None)  # an extra field on older SDKs
                    if usage:
                        usage = usage if isinstance(usage, dict) else usage.model_dump()
                        used = (usage["prompt_tokens"], usage["completion_tokens"])
            else:
                text = reply.choices[0].message.content or ""
                used = (reply.usage.prompt_tokens, reply.usage.completion_tokens) if reply.usage else (0, 0)
        else:
            extra = {"thinking": {"type": "disabled"}} if self.model == PROVIDERS["anthropic"]["model"] else None
            request = {"model": self.model, "max_tokens": MAX_TOKENS, "messages": messages, "extra_body": extra}
            if stream:
                with self.client.messages.stream(**request) as events:
                    reply = events.get_final_message()
            else:
                reply = self.client.messages.create(**request)
            text = "".join(block.text for block in reply.content if block.type == "text")
            used = (reply.usage.input_tokens, reply.usage.output_tokens)
        if self.live_calls > before:
            self.tokens[0] += used[0]
            self.tokens[1] += used[1]
        return text

    def agent(self, third_prompt: str = "Reply with one word: an animal.") -> list:
        colour = self.ask("Reply with one word: a colour.")       # step 1
        words = count_words(colour)                               # step 2
        animal = self.ask(third_prompt)                           # step 3
        fruit = self.ask("Reply with one word: a fruit.", stream=True)  # step 4
        return [colour, words, animal, fruit]


def leaks(cassette: Path, key: str) -> list:
    """Reasons this cassette would be unsafe to share; empty when it is clean."""
    problems = []
    if key in cassette.read_text(encoding="utf-8"):
        problems.append(f"{cassette.name} contains the API key")
    header, steps, _ = forkpoint.load_cassette(cassette)
    seen = 0
    for step in steps:
        for group in (step.get("meta", {}).get("headers", {}), step["response"].get("headers", {})):
            for name, value in group.items():
                if name.lower() in AUTH_HEADERS:
                    seen += 1
                    if value != "[scrubbed]":
                        problems.append(f"{cassette.name} step {step['n']}: header {name} is not scrubbed")
    if not seen:
        problems.append(f"{cassette.name} records no auth header at all, so scrubbing was not exercised")
    return problems


def check_provider(sdk: str, model: str, fake: bool, workdir: Path) -> tuple:
    """Run every check for one provider. Returns ([(label, passed, detail)], probe)."""
    probe = Probe(sdk, model, fake)
    cassette = workdir / f"{sdk}.jsonl"
    results = []

    def check(label: str, passed: bool, detail: str) -> None:
        results.append((f"{sdk}: {label}", bool(passed), detail))

    with forkpoint.session(cassette, mode="record", quiet=True) as run:
        first = probe.agent()
    steps = forkpoint.load_cassette(cassette)[1]
    check("record a 4-step run", len(steps) == 4 and probe.live_calls == 3 and run.live == 4,
          f"{len(steps)} steps in the cassette, {probe.live_calls} live API calls (expected 4 and 3)")

    before = probe.live_calls
    with forkpoint.session(cassette, mode="replay", quiet=True) as run:
        second = probe.agent()
    check("replay makes zero live calls",
          probe.live_calls == before and (run.replayed, run.live, run.forked_at) == (4, 0, None) and second == first,
          f"{probe.live_calls - before} live API calls, {run.replayed} replayed, {run.live} live, "
          f"same result: {second == first}")

    before = probe.live_calls
    with forkpoint.session(cassette, mode="replay", quiet=True) as run:
        probe.agent(third_prompt="Reply with one word: a bird.")
    check("a changed request forks at step 3",
          run.forked_at == 3 and run.replayed == 2 and probe.live_calls - before == 2,
          f"forked at step {run.forked_at}, {run.replayed} replayed, {probe.live_calls - before} live API calls "
          "(expected 3, 2 and 2)")

    # The forked run left a recording of its own: step 4 in it is a stream that really ran.
    streamed = forkpoint.load_cassette(cassette)[1][-1]["response"]
    check("the streamed step is recorded as a complete event stream",
          "data:" in streamed.get("text", "") and ("[DONE]" if sdk == "openai" else "message_stop") in streamed["text"],
          f"{streamed.get('text', '').count('data:')} server-sent events")

    files = sorted(workdir.glob(f"{sdk}*.jsonl"))  # the forked run and the .prev copy of the first
    problems = [p for path in files for p in leaks(path, probe.key)]
    check("cassettes hold no key and no unscrubbed auth header", len(files) == 2 and not problems,
          "; ".join(problems) or f"{len(files)} cassette files checked")
    return results, probe


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fake", action="store_true", help="use a scripted fake model: no key, no cost")
    parser.add_argument("--openai-model", default=PROVIDERS["openai"]["model"])
    parser.add_argument("--anthropic-model", default=PROVIDERS["anthropic"]["model"])
    parser.add_argument("--keep", action="store_true", help="keep the temporary cassettes and print where they are")
    args = parser.parse_args(argv)
    models = {"openai": args.openai_model, "anthropic": args.anthropic_model}

    chosen, skipped = [], []
    for sdk, info in PROVIDERS.items():
        try:
            importlib.import_module(sdk)
        except ImportError:
            skipped.append(f"{sdk}: the `{sdk}` package is not installed (pip install {sdk})")
            continue
        if args.fake or os.environ.get(info["env"]):
            chosen.append(sdk)
        else:
            skipped.append(f"{sdk}: {info['env']} is not set")
    if not chosen:
        print("Nothing to check.\n  " + "\n  ".join(skipped), file=sys.stderr)
        print("Set OPENAI_API_KEY and/or ANTHROPIC_API_KEY in this terminal and run again, or use\n"
              "--fake to run the same checks against a scripted fake model.", file=sys.stderr)
        return 2

    workdir = Path(tempfile.mkdtemp(prefix="forkpoint-real-check-")).resolve()
    if workdir == REPO or REPO in workdir.parents:
        print(f"refusing to record inside the repository ({workdir}); point TMPDIR/TEMP elsewhere", file=sys.stderr)
        return 2

    print(f"forkpoint {forkpoint.__version__} real-API check" + (" (FAKE transport, no network)" if args.fake else ""))
    for line in skipped:
        print(f"  skipped  {line}")
    failed, cost, priced = 0, 0.0, True
    try:
        for sdk in chosen:
            print(f"\n{sdk} ({'fake' if args.fake else models[sdk]})")
            try:
                results, probe = check_provider(sdk, models[sdk], args.fake, workdir)
            except Exception as exc:  # an API error (bad key, unknown model) fails this provider only
                detail = f"{type(exc).__name__}: {exc}".replace(os.environ.get(PROVIDERS[sdk]["env"]) or FAKE_KEY, "[key]")
                print(f"  FAIL  {sdk}: stopped by an error\n        {detail}")
                failed += 1
                continue
            for label, passed, detail in results:
                print(f"  {'PASS' if passed else 'FAIL'}  {label}\n        {detail}")
                failed += not passed
            line = f"  {probe.live_calls} live API calls, {probe.tokens[0]} input + {probe.tokens[1]} output tokens"
            if args.fake:
                print(line + ", cost $0 (fake)")
            elif models[sdk] == PROVIDERS[sdk]["model"]:
                price = PROVIDERS[sdk]["price"]
                spent = (probe.tokens[0] * price[0] + probe.tokens[1] * price[1]) / 1_000_000
                cost += spent
                print(line + f", roughly ${spent:.6f} at ${price[0]}/${price[1]} per million tokens")
            else:
                priced = False
                print(line + " (no price on file for this model)")
    finally:
        if args.keep:
            print(f"\ncassettes kept in {workdir}")
        else:
            shutil.rmtree(workdir, ignore_errors=True)

    if not args.fake:
        print(f"\nrough total cost: ${cost:.6f}" + ("" if priced else " plus the unpriced model above"))
    print(f"\n{'FAIL' if failed else 'PASS'}: {failed} check(s) failed" if failed else "\nPASS: all checks passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
