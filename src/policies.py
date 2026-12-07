"""Symbolic controllers. They see the same observation fields as the LLM."""

from __future__ import annotations

from src.config import ACTIONS


FIXED_SEQUENCE = (
    "fetch_record",
    "fetch_history",
    "run_compute",
    "check",
    "stop",
)


def fixed_workflow(obs: dict) -> str:
    step = int(obs["step"])
    if step < len(FIXED_SEQUENCE):
        return FIXED_SEQUENCE[step]
    return "stop"


def recovery_rule(obs: dict) -> str:
    if int(obs["has_record"]) == 0:
        return "fetch_record"
    if int(obs["has_history"]) == 0:
        return "fetch_history"
    if obs["compute_status"] == "none":
        return "run_compute"
    if obs["compute_status"] == "fail" and int(obs["retries"]) < 1:
        return "retry"
    if obs["compute_status"] == "fail":
        return "run_compute"
    if obs["check_status"] != "ok":
        return "check"
    return "stop"


def state_key(obs: dict) -> str:
    retries = min(int(obs["retries"]), 2)
    return "|".join(
        [
            str(int(obs["has_record"])),
            str(int(obs["has_history"])),
            str(obs["compute_status"]),
            str(obs["check_status"]),
            str(retries),
            str(int(obs["step"])),
        ]
    )


def argmax(values: list[float]) -> int:
    best = 0
    for index in range(1, len(values)):
        if values[index] > values[best]:
            best = index
    return best


class QPolicy:
    def __init__(self, table: dict[str, list[float]]):
        self.table = table

    def __call__(self, obs: dict) -> str:
        values = self.table.get(state_key(obs), [0.0] * len(ACTIONS))
        return ACTIONS[argmax(values)]


SYMBOLIC = {
    "fixed": fixed_workflow,
    "rule": recovery_rule,
}
