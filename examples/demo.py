"""forkpoint demo. No API key needed: it starts from the committed cassette.

    python examples/demo.py           replay the recorded (buggy) run: 10 steps, $0
    python examples/demo.py --fixed   same agent with step 7 fixed: steps 1-6 replayed,
                                      fork at step 7, steps 7-10 live
    python examples/demo.py --record  re-record the sample cassette

"Live" steps go to a scripted fake model (see trip_agent.py) unless you opt in to the
real API with FORKPOINT_DEMO_REAL=1 and OPENAI_API_KEY set.
"""
import argparse
from pathlib import Path

import forkpoint
import trip_agent

CASSETTE = Path(__file__).parent / "cassettes" / "trip_broken.jsonl"

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--fixed", action="store_true", help="run the agent with the step-7 bug fixed")
parser.add_argument("--record", action="store_true", help="re-record the sample cassette (buggy run)")
parser.add_argument("--fork-from", type=int, metavar="N", help="force live calls from step N")
args = parser.parse_args()

# update=False keeps the committed sample as it is; normally a forked run replaces the cassette.
run = forkpoint.replayable(CASSETTE, mode="record" if args.record else "replay",
                           fork_from=args.fork_from, update=False)(trip_agent.plan_trip)
print("agent says:", run(fixed=args.fixed and not args.record))
