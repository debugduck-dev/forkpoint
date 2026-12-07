"""A small trip-budget agent with a bug at step 7. See demo.py.

10 steps: LLM calls (1, 3, 5, 8, 10) interleaved with tools (2, 4, 6, 7, 9).
Step 7 computes the budget for 1 night instead of 3, so the agent wrongly reports that
the trip fits the limit. Calling `plan_trip(fixed=True)` stands in for editing that line.
"""
import os
import re

import forkpoint
from forkpoint.testing import FakeLLM

MODEL = os.environ.get("FORKPOINT_DEMO_MODEL", "gpt-4o-mini")
NIGHTS = 3
LIMIT_USD = 400


@forkpoint.tool
def search_flights(origin, destination):
    return {"airline": "TAP", "price_eur": 180}


@forkpoint.tool
def search_hotels(city, nights):
    return {"name": "Casa do Bairro", "price_per_night_eur": 95}


@forkpoint.tool
def get_fx_rate(base, quote):
    return 1.08


@forkpoint.tool
def compute_budget(flight_eur, hotel_per_night_eur, nights, fx_rate):
    return round((flight_eur + hotel_per_night_eur * nights) * fx_rate, 2)


@forkpoint.tool
def check_limit(total_usd, limit_usd):
    return {"within_limit": total_usd <= limit_usd, "difference_usd": round(abs(limit_usd - total_usd), 2)}


def _scripted_model(body):
    """Stands in for the model when no API key is in play: canned, deterministic replies."""
    prompt = body["messages"][-1]["content"]
    if prompt.startswith("Plan"):
        return "1) find a flight 2) find a hotel 3) convert to USD 4) check the limit"
    if prompt.startswith("Pick a flight"):
        return "Take the TAP flight at 180 EUR."
    if prompt.startswith("Pick a hotel"):
        return "Book Casa do Bairro at 95 EUR per night."
    total = re.search(r"total_usd=([\d.]+)", prompt).group(1)
    if prompt.startswith("Summarize"):
        return f"Flight plus {NIGHTS} hotel nights comes to ${total}."
    over = "within_limit=False" in prompt
    return (f"The Lisbon trip costs ${total}, which is {'over' if over else 'within'} "
            f"your ${LIMIT_USD} limit.")


def make_client():
    if os.environ.get("FORKPOINT_DEMO_REAL") and os.environ.get("OPENAI_API_KEY"):
        from openai import OpenAI
        return OpenAI()
    return FakeLLM(_scripted_model).client()


def ask(client, prompt):
    reply = client.chat.completions.create(model=MODEL, messages=[{"role": "user", "content": prompt}])
    return reply.choices[0].message.content


def plan_trip(fixed=False):
    client = make_client()
    ask(client, f"Plan a {NIGHTS}-night trip from Berlin to Lisbon under ${LIMIT_USD}.")       # 1
    flight = search_flights("BER", "LIS")                                                      # 2
    ask(client, f"Pick a flight: {flight}")                                                    # 3
    hotel = search_hotels("Lisbon", nights=NIGHTS)                                             # 4
    ask(client, f"Pick a hotel: {hotel}")                                                      # 5
    rate = get_fx_rate("EUR", "USD")                                                           # 6
    nights = NIGHTS if fixed else hotel.get("nights", 1)  # the bug: search_hotels returns no "nights"
    total = compute_budget(flight["price_eur"], hotel["price_per_night_eur"], nights=nights, fx_rate=rate)  # 7
    ask(client, f"Summarize the cost: total_usd={total}")                                      # 8
    verdict = check_limit(total, LIMIT_USD)                                                    # 9
    stream = client.chat.completions.create(                                                   # 10, streamed
        model=MODEL, stream=True,
        messages=[{"role": "user", "content":
                   f"Final answer for the traveller: total_usd={total} within_limit={verdict['within_limit']}"}])
    return "".join(chunk.choices[0].delta.content or "" for chunk in stream if chunk.choices)
