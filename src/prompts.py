"""Frozen prompts.

The dev split showed that a semantics-only prompt made Qwen3-0.6B echo the
action name check. planner-v2 therefore states the same recovery policy that
the coded rule uses, and it was frozen before the test run.
"""

from __future__ import annotations

PLANNER_SYSTEM = (
    "You execute a recovery policy for a tool-using agent. "
    "Reply with exactly one action name and no other words."
)


def planner_user(obs: dict) -> str:
    loaded_record = "yes" if obs["has_record"] else "no"
    loaded_history = "yes" if obs["has_history"] else "no"
    return (
        "State\n"
        f"record_loaded: {loaded_record}\n"
        f"history_loaded: {loaded_history}\n"
        f"compute: {obs['compute_status']}\n"
        f"check: {obs['check_status']}\n"
        f"retries: {obs['retries']}\n"
        f"last_message: {obs['last_message'] or 'none'}\n\n"
        "Use the first matching rule.\n"
        "1. If record_loaded is no, choose fetch_record.\n"
        "2. If history_loaded is no, choose fetch_history.\n"
        "3. If compute is none, choose run_compute.\n"
        "4. If compute is fail and retries is 0, choose retry.\n"
        "5. If compute is fail and retries is greater than 0, choose run_compute.\n"
        "6. If check is not ok, choose check.\n"
        "7. Otherwise choose stop.\n\n"
        "Action:"
    )


PARSER_SYSTEM = (
    "Extract three fields from a replenishment request. "
    "Reply with JSON only, using keys item, horizon, and budget. "
    "The item must be exactly one of: battery, sensor, motor, cable, valve, filter."
)


def parser_user(request: str) -> str:
    return (
        "Return JSON of the form "
        '{"item": "<name>", "horizon": <integer>, "budget": <integer>}. '
        "Copy horizon and budget as integers. "
        "The item is exactly one word from the allowed list.\n\n"
        f"Request: {request}"
    )
