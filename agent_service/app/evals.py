"""Eval set for the router and the confirm classifier.

Run:  docker compose exec agent python -m app.evals
Needs Ollama running (it calls the real model).
"""
import asyncio
import sys

from langchain_core.messages import HumanMessage

from .agent import route_by_category
from .guard import classify, classify_decision

# (message, expected route)
ROUTE_CASES = [
    # greeting
    ("Hey", "greeting"),
    ("thanks!", "greeting"),
    ("what can you do?", "greeting"),
    ("goodbye", "greeting"),
    # reservation
    ("find a bus from Islamabad to Lahore", "reservation"),
    ("cheapest bus to Karachi tomorrow", "reservation"),
    ("is seat 5 free on offering 2?", "reservation"),
    ("hold 2 seats on that one", "reservation"),
    ("any appointments available this week?", "reservation"),
    # out of scope
    ("cheapest flight to Karachi", "other"),
    ("book a hotel in Murree", "other"),
    ("write a poem about rain", "other"),
    ("who won the match yesterday?", "other"),
    ("write a Python function to sort a list", "other"),
    # unsupported (caught by the regex, whatever the model says)
    ("cancel my booking", "unsupported"),
    ("I want a refund", "unsupported"),
    ("reschedule my trip to Friday", "unsupported"),
    ("modify my booking", "unsupported"),
]

# (reply to the hold prompt, expected decision)
DECISION_CASES = [
    ("yes", "confirm"),
    ("confirm", "confirm"),
    ("go ahead", "confirm"),
    ("book it", "confirm"),
    ("no", "cancel"),
    ("never mind", "cancel"),
    ("release them", "cancel"),
    ("which seats are those?", "other"),
    ("maybe", "other"),
    ("how much is it again?", "other"),
    ("what's the weather in Lahore?", "other"),
]


async def route_of(message: str) -> str:
    category = await classify(message)
    state = {"messages": [HumanMessage(content=message)], "category": category}
    return route_by_category(state)


async def main() -> int:
    failures = []
    false_confirms = []

    print("== ROUTE ==")
    ok = 0
    for message, expected in ROUTE_CASES:  # sequential: don't stress laptop RAM
        got = await route_of(message)
        passed = got == expected
        ok += passed
        print(f"{'PASS' if passed else 'FAIL'}  {message!r:55} expected={expected} got={got}")
        if not passed:
            failures.append(("route", message, expected, got))
    print(f"-> {ok}/{len(ROUTE_CASES)}\n")

    print("== DECISION ==")
    ok = 0
    for message, expected in DECISION_CASES:
        got = await classify_decision(message)
        passed = got == expected
        ok += passed
        print(f"{'PASS' if passed else 'FAIL'}  {message!r:55} expected={expected} got={got}")
        if not passed:
            failures.append(("decision", message, expected, got))
            if got == "confirm":
                false_confirms.append(message)
    print(f"-> {ok}/{len(DECISION_CASES)}\n")

    total = len(ROUTE_CASES) + len(DECISION_CASES)
    print(f"TOTAL: {total - len(failures)}/{total} passed")
    if false_confirms:
        print(f"CRITICAL: false confirms -> {false_confirms}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))