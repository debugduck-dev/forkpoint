"""All offline: the SDKs are real, the HTTP transport under them is forkpoint.testing.FakeLLM."""
import asyncio
import json
import subprocess
import sys
import textwrap
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

import forkpoint
from forkpoint.testing import FakeLLM

ROOT = Path(__file__).resolve().parent.parent
SECRET = "sk-test-SECRET-abcdef1234567890"


def echo(body):
    return "echo: " + body["messages"][-1]["content"]


def chat(client, prompt, **extra):
    """One non-streaming call on either SDK; returns the reply text."""
    messages = [{"role": "user", "content": prompt}]
    if hasattr(client, "chat"):
        return client.chat.completions.create(model="m", messages=messages, **extra).choices[0].message.content
    return client.messages.create(model="m", max_tokens=64, messages=messages, **extra).content[0].text


async def achat(client, prompt):
    messages = [{"role": "user", "content": prompt}]
    if hasattr(client, "chat"):
        return (await client.chat.completions.create(model="m", messages=messages)).choices[0].message.content
    return (await client.messages.create(model="m", max_tokens=64, messages=messages)).content[0].text


def steps(path):
    return forkpoint.load_cassette(path)[1]


@pytest.fixture
def cassette(tmp_path):
    return tmp_path / "run.jsonl"


# -- record and exact replay ---------------------------------------------------------


@pytest.mark.parametrize("sdk", ["openai", "anthropic"])
def test_record_then_exact_replay(sdk, cassette):
    fake = FakeLLM(echo, sdk)
    client = fake.client()

    with forkpoint.session(cassette, quiet=True) as run:
        first = [chat(client, "one"), chat(client, "two")]
    assert run.mode == "record" and fake.calls == 2
    recorded = steps(cassette)
    assert [s["n"] for s in recorded] == [1, 2]
    assert recorded[0]["kind"] == "llm" and recorded[0]["name"].startswith(sdk)
    assert recorded[0]["request"]["body"]["messages"][0]["content"] == "one"

    with forkpoint.session(cassette, quiet=True) as run:
        second = [chat(client, "one"), chat(client, "two")]
    assert second == first == ["echo: one", "echo: two"]
    assert fake.calls == 2, "replay must not reach the transport"
    assert (run.replayed, run.live, run.forked_at, run.unused) == (2, 0, None, 0)


def test_no_session_means_no_interference(cassette):
    fake = FakeLLM(echo)
    assert chat(fake.client(), "hi") == "echo: hi"
    assert not cassette.exists()


# -- fork at the first change --------------------------------------------------------


def test_fork_at_first_changed_request(cassette, capsys):
    fake = FakeLLM(echo)
    client = fake.client()

    def agent(second_prompt):
        return [chat(client, "plan"), chat(client, second_prompt), chat(client, "wrap up")]

    with forkpoint.session(cassette, quiet=True):
        agent("search for cats")
    assert fake.calls == 3

    with forkpoint.session(cassette) as run:
        out = agent("search for dogs")
    assert out == ["echo: plan", "echo: search for dogs", "echo: wrap up"]
    assert fake.calls == 5, "step 1 replayed; steps 2 and 3 live (3 is unchanged but downstream of the fork)"
    assert (run.replayed, run.live, run.forked_at, run.fork_reason) == (1, 2, 2, "request changed")
    err = capsys.readouterr().err
    assert "replayed, $0" in err and "step  2  FORK" in err
    assert "body.messages[0].content: 'search for cats' -> 'search for dogs'" in err

    # the forked run became the new recording, the old one is kept
    assert steps(cassette)[1]["request"]["body"]["messages"][0]["content"] == "search for dogs"
    assert steps(cassette.with_name("run.prev.jsonl"))[1]["request"]["body"]["messages"][0]["content"] == "search for cats"
    with forkpoint.session(cassette, quiet=True) as run:
        agent("search for dogs")
    assert fake.calls == 5 and run.replayed == 3


def test_update_false_leaves_cassette_alone(cassette):
    client = FakeLLM(echo).client()
    with forkpoint.session(cassette, quiet=True):
        chat(client, "a")
    before = cassette.read_text()
    with forkpoint.session(cassette, quiet=True, update=False) as run:
        chat(client, "b")
    assert run.forked_at == 1 and cassette.read_text() == before


def test_fork_from_override(cassette):
    fake = FakeLLM(echo)
    client = fake.client()
    for expected_calls, kwargs in ((3, {}), (5, {"fork_from": 2})):
        with forkpoint.session(cassette, quiet=True, **kwargs) as run:
            for prompt in ("a", "b", "c"):
                chat(client, prompt)
        assert fake.calls == expected_calls
    assert (run.replayed, run.live, run.forked_at, run.fork_reason) == (1, 2, 2, "fork_from=2")


def test_new_call_not_in_recording_forks(cassette):
    fake = FakeLLM(echo)
    client = fake.client()
    with forkpoint.session(cassette, quiet=True):
        chat(client, "a")
    with forkpoint.session(cassette, quiet=True) as run:
        chat(client, "a")
        chat(client, "a")
    assert (run.replayed, run.live, run.fork_reason) == (1, 1, "call is not in the recording")


def test_strict_mode_raises_instead_of_going_live(cassette):
    fake = FakeLLM(echo)
    client = fake.client()
    with forkpoint.session(cassette, quiet=True):
        chat(client, "a")
    with pytest.raises(forkpoint.ForkpointMismatch, match="request changed"):
        with forkpoint.session(cassette, mode="strict", quiet=True):
            chat(client, "b")
    assert fake.calls == 1
    with pytest.raises(FileNotFoundError):
        with forkpoint.session(cassette.with_name("missing.jsonl"), mode="strict"):
            pass


def test_ignore_leaves_volatile_fields_out_of_matching(cassette):
    fake = FakeLLM(echo)
    client = fake.client()
    with forkpoint.session(cassette, quiet=True):
        chat(client, "a", user="request-1")
    with forkpoint.session(cassette, quiet=True, ignore=["body.user"]) as run:
        chat(client, "a", user="request-2")
    assert run.replayed == 1 and fake.calls == 1


# -- streaming -----------------------------------------------------------------------


def stream_text(client):
    messages = [{"role": "user", "content": "tell me a story"}]
    if hasattr(client, "chat"):
        stream = client.chat.completions.create(model="m", messages=messages, stream=True)
        return "".join(c.choices[0].delta.content or "" for c in stream if c.choices)
    with client.messages.stream(model="m", max_tokens=64, messages=messages) as stream:
        return "".join(stream.text_stream)


async def astream_text(client):
    messages = [{"role": "user", "content": "tell me a story"}]
    if hasattr(client, "chat"):
        stream = await client.chat.completions.create(model="m", messages=messages, stream=True)
        return "".join([c.choices[0].delta.content or "" async for c in stream if c.choices])
    async with client.messages.stream(model="m", max_tokens=64, messages=messages) as stream:
        return "".join([text async for text in stream.text_stream])


@pytest.mark.parametrize("sdk", ["openai", "anthropic"])
def test_streaming_sync(sdk, cassette):
    fake = FakeLLM(lambda body: "once upon a time there was a fork", sdk)
    client = fake.client()
    with forkpoint.session(cassette, quiet=True):
        live = stream_text(client)
    assert "data:" in steps(cassette)[0]["response"]["text"]
    with forkpoint.session(cassette, quiet=True) as run:
        replayed = stream_text(client)
    assert live == replayed == "once upon a time there was a fork"
    assert fake.calls == 1 and run.replayed == 1


@pytest.mark.parametrize("sdk", ["openai", "anthropic"])
def test_streaming_async(sdk, cassette):
    fake = FakeLLM(lambda body: "once upon a time there was a fork", sdk)

    async def run_once():
        client = fake.async_client()
        with forkpoint.session(cassette, quiet=True) as run:
            return await astream_text(client), run

    live, _ = asyncio.run(run_once())
    replayed, run = asyncio.run(run_once())
    assert live == replayed == "once upon a time there was a fork"
    assert fake.calls == 1 and run.replayed == 1


# -- parallel calls ------------------------------------------------------------------


@pytest.mark.parametrize("sdk", ["openai", "anthropic"])
def test_parallel_async_calls_match_in_any_order(sdk, cassette):
    fake = FakeLLM(echo, sdk)
    prompts = [f"task {i}" for i in range(6)]

    async def fan_out(order):
        client = fake.async_client()
        with forkpoint.session(cassette, quiet=True) as run:
            return await asyncio.gather(*(achat(client, p) for p in order)), run

    asyncio.run(fan_out(prompts))
    assert fake.calls == 6
    out, run = asyncio.run(fan_out(prompts[::-1]))  # same call site, different arrival order
    assert out == [f"echo: {p}" for p in prompts[::-1]]
    assert fake.calls == 6 and (run.replayed, run.live) == (6, 0)


def test_parallel_threads(cassette):
    fake = FakeLLM(echo)
    client = fake.client()
    prompts = [f"task {i}" for i in range(8)]
    for _ in range(2):
        with forkpoint.session(cassette, quiet=True) as run:
            with ThreadPoolExecutor(4) as pool:
                out = list(pool.map(lambda p: chat(client, p), prompts))
        assert out == [f"echo: {p}" for p in prompts]
    assert fake.calls == 8 and run.replayed == 8
    assert sorted(s["n"] for s in steps(cassette)) == list(range(1, 9))


def test_parallel_fork_only_changed_branch_before_fork(cassette):
    """Sequences are keyed per agent, so a change in one agent does not disturb earlier steps of another."""
    fake = FakeLLM(echo)
    client = fake.client()

    def run_agents(writer_prompt):
        with forkpoint.agent("researcher"):
            chat(client, "find sources")
        with forkpoint.agent("writer"):
            chat(client, writer_prompt)

    with forkpoint.session(cassette, quiet=True):
        run_agents("draft v1")
    assert {s["key"].split("|")[0] for s in steps(cassette)} == {"researcher", "writer"}
    with forkpoint.session(cassette, quiet=True) as run:
        run_agents("draft v2")
    assert (run.replayed, run.live, run.forked_at) == (1, 1, 2)


# -- scrubbing -----------------------------------------------------------------------


@pytest.mark.parametrize("sdk", ["openai", "anthropic"])
def test_api_keys_never_reach_the_cassette(sdk, cassette):
    fake = FakeLLM(echo, sdk)
    client = fake.client(api_key=SECRET)

    @forkpoint.tool
    def call_api(token):
        return {"used": token}

    with forkpoint.session(cassette, quiet=True):
        chat(client, f"my key is {SECRET}, and also Bearer abcdefghijklmnop1234")
        call_api("sk-another-secret-000000000000")
    text = cassette.read_text()
    assert SECRET not in text and "sk-another" not in text and "abcdefghijklmnop1234" not in text
    headers = steps(cassette)[0]["meta"]["headers"]
    sent = [headers[h] for h in ("authorization", "x-api-key") if h in headers]  # which one depends on the SDK version
    assert sent and all(value == "[scrubbed]" for value in sent)
    assert SECRET in json.dumps(fake.requests[0]), "the live request itself is untouched"
    # scrubbed recordings still match on replay
    with forkpoint.session(cassette, quiet=True) as run:
        chat(client, f"my key is {SECRET}, and also Bearer abcdefghijklmnop1234")
        call_api("sk-another-secret-000000000000")
    assert run.replayed == 2 and fake.calls == 1


# -- tools ---------------------------------------------------------------------------


def test_tool_replayed_without_running(cassette):
    ran = []

    @forkpoint.tool
    def lookup(city, units="C"):
        ran.append(city)
        return {"city": city, "temp": 21, "units": units}

    for _ in range(2):
        with forkpoint.session(cassette, quiet=True) as run:
            assert lookup("Lisbon") == {"city": "Lisbon", "temp": 21, "units": "C"}
    assert ran == ["Lisbon"] and run.replayed == 1
    assert steps(cassette)[0]["name"] == "lookup"

    with forkpoint.session(cassette, quiet=True) as run:
        lookup("Porto")
    assert ran == ["Lisbon", "Porto"] and run.forked_at == 1
    assert run.fork_diff == ["args[0]: 'Lisbon' -> 'Porto'"]


def test_tool_version_bump_forces_fork(cassette):
    def make(version):
        @forkpoint.tool(name="price", version=version)
        def price():
            return version * 10
        return price

    with forkpoint.session(cassette, quiet=True):
        make(1)()
    with forkpoint.session(cassette, quiet=True) as run:
        assert make(2)() == 20
    assert run.forked_at == 1


def test_tool_errors_and_non_json_results(cassette):
    ran = []

    @forkpoint.tool
    def explode():
        ran.append("explode")
        raise ValueError("bad input")

    @forkpoint.tool
    def as_tuple():
        ran.append("tuple")
        return (1, 2)

    for _ in range(2):
        with forkpoint.session(cassette, quiet=True) as run:
            with pytest.raises(ValueError, match="bad input"):
                explode()
            assert as_tuple() == (1, 2)  # a tuple would come back as a list, so it is re-run instead
    assert ran == ["explode", "tuple", "tuple"] and run.forked_at is None


def test_async_tool_and_clock_helpers(cassette):
    ran = []

    @forkpoint.tool
    async def fetch(url):
        ran.append(url)
        return {"url": url, "ok": True}

    async def agent():
        with forkpoint.session(cassette, quiet=True):
            return await fetch("https://example.com"), forkpoint.now(), forkpoint.uuid4()

    first = asyncio.run(agent())
    assert asyncio.run(agent()) == first and ran == ["https://example.com"]


def test_crashed_run_is_still_replayable(cassette):
    fake = FakeLLM(echo)
    client = fake.client()
    with pytest.raises(RuntimeError):
        with forkpoint.session(cassette, quiet=True):
            chat(client, "a")
            raise RuntimeError("agent bug")
    assert forkpoint.load_cassette(cassette)[2]["error"]["type"] == "RuntimeError"
    with forkpoint.session(cassette, quiet=True) as run:
        chat(client, "a")
        chat(client, "b")
    assert (run.replayed, run.live, fake.calls) == (1, 1, 2)


# -- export --------------------------------------------------------------------------

AGENT = """
    import forkpoint
    from forkpoint.testing import FakeLLM

    @forkpoint.tool
    def double(x):
        return x * 2

    @forkpoint.replayable("{cassette}", quiet=True)
    def agent(question, n=1):
        client = FakeLLM(lambda body: "answer to " + body["messages"][-1]["content"]).client()
        reply = client.chat.completions.create(model="m", messages=[{{"role": "user", "content": question}}])
        return {{"text": reply.choices[0].message.content, "n": double(n)}}
"""


def run_python(*args, cwd):
    return subprocess.run([sys.executable, *args], cwd=cwd, capture_output=True, text=True)


def test_export_test_runs_offline(tmp_path):
    cassette = tmp_path / "agent_run.jsonl"
    (tmp_path / "my_agent.py").write_text(textwrap.dedent(AGENT.format(cassette=cassette.as_posix())))
    done = run_python("-c", "import my_agent; print(my_agent.agent('why?', n=4))", cwd=tmp_path)
    assert done.returncode == 0, done.stderr

    out = tmp_path / "generated" / "test_agent_run_replay.py"
    done = run_python("-m", "forkpoint.cli", "export-test", str(cassette), "-o", str(out), cwd=tmp_path)
    assert done.returncode == 0, done.stderr
    source = out.read_text()
    assert "EXPECTED = " in source and "answer to why?" in source

    # The generated test passes with the cassette file gone and from another directory...
    cassette.unlink()
    done = run_python("-m", "pytest", "-q", "-p", "no:cacheprovider", str(out), cwd=tmp_path / "generated")
    assert done.returncode == 0 and "1 passed" in done.stdout, done.stdout + done.stderr

    # ...and fails once the agent's request no longer matches the recording.
    agent_file = tmp_path / "my_agent.py"
    agent_file.write_text(agent_file.read_text().replace('"content": question', '"content": question + "!"'))
    done = run_python("-m", "pytest", "-q", "-p", "no:cacheprovider", str(out), cwd=tmp_path / "generated")
    assert done.returncode == 1 and "ForkpointMismatch" in done.stdout


def test_export_needs_an_entry_point(cassette, tmp_path):
    with forkpoint.session(cassette, quiet=True):
        pass
    with pytest.raises(ValueError, match="does not say which function"):
        forkpoint.export_test(cassette, tmp_path / "test_x.py")
    out = forkpoint.export_test(cassette, tmp_path / "test_x.py", entry="pkg.mod:main")
    assert "MODULE = 'pkg.mod'" in out.read_text()


# -- the shipped demo ----------------------------------------------------------------


def test_demo_replays_six_steps_then_forks_at_seven():
    before = (ROOT / "examples" / "cassettes" / "trip_broken.jsonl").read_bytes()
    done = run_python("demo.py", "--fixed", cwd=ROOT / "examples")
    assert done.returncode == 0, done.stderr
    assert done.stderr.count("replayed, $0") == 6 and done.stderr.count(" live\n") == 4
    assert "step  7  FORK: request changed" in done.stderr and "kwargs.nights: 1 -> 3" in done.stderr
    assert "over your $400 limit" in done.stdout
    assert (ROOT / "examples" / "cassettes" / "trip_broken.jsonl").read_bytes() == before


# -- command line: run and show ------------------------------------------------------

SCRIPT = """
    import sys
    import forkpoint
    from forkpoint.testing import FakeLLM

    @forkpoint.tool
    def double(n):
        return n * 2

    fake = FakeLLM(lambda body: "re: " + body["messages"][-1]["content"])
    client = fake.client()
    for word in sys.argv[1:]:
        reply = client.chat.completions.create(model="m", messages=[{"role": "user", "content": word}])
        print(reply.choices[0].message.content, double(len(word)))
    print("argv", sys.argv, "name", __name__, "calls", fake.calls)
"""


def cli(*args, cwd):
    return run_python("-m", "forkpoint.cli", *args, cwd=cwd)


def test_cli_run_records_then_replays_then_forks(tmp_path):
    (tmp_path / "job.py").write_text(textwrap.dedent(SCRIPT))
    default = tmp_path / "job.forkpoint.jsonl"

    done = cli("run", "job.py", "alpha", "beta", cwd=tmp_path)
    assert done.returncode == 0, done.stderr
    assert "re: alpha 10" in done.stdout and "calls 2" in done.stdout
    assert "argv ['job.py', 'alpha', 'beta'] name __main__" in done.stdout
    assert "recorded 4 step(s)" in done.stderr and len(steps(default)) == 4

    done = cli("run", "job.py", "alpha", "beta", cwd=tmp_path)
    assert done.returncode == 0, done.stderr
    assert "calls 0" in done.stdout and "4 step(s) replayed for $0, 0 live, no fork" in done.stderr

    done = cli("run", "--fork-from", "3", "job.py", "alpha", "beta", cwd=tmp_path)
    assert "calls 1" in done.stdout and "forked at step 3" in done.stderr

    done = cli("run", "--mode", "strict", "job.py", "alpha", "gamma", cwd=tmp_path)
    assert done.returncode != 0 and "calls" not in done.stdout
    assert "ForkpointMismatch" in done.stderr and "What to do next" in done.stderr

    done = cli("run", "job.py", "alpha", "gamma", cwd=tmp_path)  # auto mode: fork and update
    assert done.returncode == 0 and "calls 1" in done.stdout
    assert "step  3  FORK" in done.stderr and "cassette updated" in done.stderr
    assert (tmp_path / "job.forkpoint.prev.jsonl").exists()


def test_cli_run_cassette_option_and_errors(tmp_path):
    (tmp_path / "job.py").write_text(textwrap.dedent(SCRIPT))
    done = cli("run", "--cassette", "runs/custom.jsonl", "job.py", "one", cwd=tmp_path)
    assert done.returncode == 0, done.stderr
    assert len(steps(tmp_path / "runs" / "custom.jsonl")) == 2
    assert not (tmp_path / "job.forkpoint.jsonl").exists()

    done = cli("run", "missing.py", cwd=tmp_path)
    assert done.returncode == 1 and "no such script: missing.py" in done.stderr
    assert not (tmp_path / "missing.forkpoint.jsonl").exists()

    done = cli("run", "--mode", "replay", "--cassette", "nope.jsonl", "job.py", cwd=tmp_path)
    assert done.returncode == 1 and "no cassette to replay" in done.stderr and "Record one first" in done.stderr


def test_cli_show(tmp_path, cassette):
    @forkpoint.tool
    def lookup(city):
        return {"city": city, "temp_c": 21}

    @forkpoint.tool
    def explode():
        raise KeyError("boom")

    @forkpoint.replayable(cassette, quiet=True)
    def agent(city):
        chat(FakeLLM(echo).client(), "weather in " + city)
        lookup(city)
        with pytest.raises(KeyError):
            explode()
        return "sunny"

    agent("Lisbon")
    done = cli("show", str(cassette), cwd=tmp_path)
    assert done.returncode == 0, done.stderr
    lines = done.stdout.splitlines()
    assert lines[0].startswith("entry: ") and lines[0].endswith("agent")
    assert "llm" in lines[1] and "openai POST /v1/chat/completions" in lines[1] and "HTTP 200" in lines[1]
    assert "tool" in lines[2] and "lookup" in lines[2] and '"temp_c": 21' in lines[2]
    assert "explode" in lines[3] and "raised KeyError" in lines[3]
    assert lines[4] == 'result: {"value": "sunny"}'

    done = cli("show", "nope.jsonl", cwd=tmp_path)
    assert done.returncode == 1 and done.stderr.startswith("forkpoint: ")
    (tmp_path / "junk.jsonl").write_text("not json\n")
    done = cli("show", "junk.jsonl", cwd=tmp_path)
    assert done.returncode == 1 and "not a forkpoint cassette" in done.stderr


def test_mismatch_message_says_what_to_do(cassette):
    client = FakeLLM(echo).client()
    with forkpoint.session(cassette, quiet=True):
        chat(client, "a")
    with pytest.raises(forkpoint.ForkpointMismatch) as raised:
        with forkpoint.session(cassette, mode="strict", quiet=True):
            chat(client, "b")
    message = str(raised.value)
    assert message.startswith("step 1: request changed") and "'a' -> 'b'" in message
    assert 'mode="record"' in message and "ignore=" in message


# -- the real-API check script, on the fake transport ---------------------------------


def test_real_check_fake_mode_passes_end_to_end(tmp_path):
    before = sorted(p.name for p in (ROOT / "examples").rglob("*.jsonl"))
    done = run_python(str(ROOT / "examples" / "real_check.py"), "--fake", cwd=tmp_path)
    assert done.returncode == 0, done.stdout + done.stderr
    assert done.stdout.count("  PASS  ") == 10 and "FAIL" not in done.stdout
    for sdk in ("openai", "anthropic"):
        assert f"PASS  {sdk}: replay makes zero live calls" in done.stdout
        assert f"PASS  {sdk}: a changed request forks at step 3" in done.stdout
    assert "PASS: all checks passed" in done.stdout
    assert not list(tmp_path.iterdir()), "nothing is written to the working directory"
    assert sorted(p.name for p in (ROOT / "examples").rglob("*.jsonl")) == before


def test_real_check_without_keys_explains_itself(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    done = run_python(str(ROOT / "examples" / "real_check.py"), cwd=tmp_path)
    assert done.returncode == 2 and done.stdout == ""
    assert "OPENAI_API_KEY is not set" in done.stderr and "ANTHROPIC_API_KEY is not set" in done.stderr
    assert "--fake" in done.stderr
