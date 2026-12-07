"""Command line: forkpoint export-test | show | run."""
from __future__ import annotations

import argparse
import json
import runpy
import sys
from pathlib import Path
from typing import Optional

from ._export import export_test
from ._session import MODES, load_cassette, session


def _show(path: str) -> None:
    header, steps, result = load_cassette(path)
    entry = header.get("entry")
    if entry:
        print(f"entry: {entry['module']}:{entry['qualname']}")
    for step in steps:
        response = step["response"]
        if step["kind"] == "llm":
            outcome = f"HTTP {response['status']}"
        elif "error" in response:
            outcome = f"raised {response['error']['type']}"
        else:
            outcome = json.dumps(response.get("result", response.get("repr")), default=repr)
        if len(outcome) > 60:
            outcome = outcome[:57] + "..."
        print(f"{step['n']:>3}  {step['kind']:<4} {step['name']:<40} {outcome}")
    if result:
        print("result:", json.dumps({k: v for k, v in result.items() if k != "type"}, default=repr)[:200])


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(prog="forkpoint", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    export = sub.add_parser("export-test", help="write an offline pytest that replays a cassette")
    export.add_argument("cassette")
    export.add_argument("-o", "--out", help="test file to write (default: test_<cassette>_replay.py)")
    export.add_argument("--entry", help="module:function to call, if the cassette does not record it")
    export.add_argument("--name", help="name of the generated test function")

    show = sub.add_parser("show", help="list the steps in a cassette")
    show.add_argument("cassette")

    run = sub.add_parser("run", help="run a Python script inside a forkpoint session")
    run.add_argument("--cassette", help="default: <script>.forkpoint.jsonl")
    run.add_argument("--mode", choices=MODES)
    run.add_argument("--fork-from", type=int, metavar="N")
    run.add_argument("script")
    run.add_argument("args", nargs=argparse.REMAINDER)

    args = parser.parse_args(argv)
    try:
        if args.command == "export-test":
            print(f"wrote {export_test(args.cassette, args.out, args.entry, args.name)}")
        elif args.command == "show":
            _show(args.cassette)
        else:
            if not Path(args.script).is_file():
                raise FileNotFoundError(f"no such script: {args.script}")
            cassette = args.cassette or str(Path(args.script).with_suffix(".forkpoint.jsonl"))
            sys.argv = [args.script] + args.args
            sys.path.insert(0, str(Path(args.script).resolve().parent))
            with session(cassette, mode=args.mode, fork_from=args.fork_from):
                runpy.run_path(args.script, run_name="__main__")
    except json.JSONDecodeError as exc:
        print(f"forkpoint: {args.cassette or 'the cassette'} is not a forkpoint cassette "
              f"(invalid JSON: {exc})", file=sys.stderr)
        return 1
    except (ValueError, FileNotFoundError) as exc:
        print(f"forkpoint: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
