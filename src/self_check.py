"""Checks that do not load the language model."""

from __future__ import annotations

import sys
from pathlib import Path

from src.env import ExecutionEnv
from src.policies import SYMBOLIC, QPolicy
from src.qlearning import load_table
from src.rollout import run_episode
from src.tasks import load_tasks, suggested_quantity


ROOT = Path(__file__).resolve().parents[1]


def _expect(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(message)


def _completion(tasks: list[dict], choose) -> dict[str, float]:
    totals = {"clean": [0, 0], "missing": [0, 0], "tool_failure": [0, 0]}
    actions = {"clean": [], "missing": [], "tool_failure": []}
    for task in tasks:
        record = run_episode(task, lambda obs, choose=choose: (choose(obs), None))
        totals[record["scenario"]][0] += 1
        totals[record["scenario"]][1] += int(record["success"])
        actions[record["scenario"]].append(record["actions"])
    rates = {}
    for scenario, (count, success) in totals.items():
        rates[scenario] = success / count
        mean_actions = sum(actions[scenario]) / count
        rates[scenario + "_actions"] = mean_actions
    return rates


def main() -> None:
    test = load_tasks(ROOT / "data", "test")
    _expect(len(test) == 120, "expected 120 frozen test tasks")
    for task in test:
        env = ExecutionEnv(task)
        env.reset()
        _expect(suggested_quantity(task) == task["gold_quantity"], task["task_id"])

    fixed = _completion(test, SYMBOLIC["fixed"])
    _expect(fixed["clean"] == 1.0, "fixed workflow should solve every clean task")
    _expect(fixed["missing"] == 1.0, "fixed workflow should solve every missing-input task")
    _expect(fixed["tool_failure"] == 0.0, "fixed workflow should fail every tool-failure task")
    _expect(fixed["clean_actions"] == 5.0, "fixed workflow should take 5 actions")

    rule = _completion(test, SYMBOLIC["rule"])
    _expect(rule["clean"] == 1.0 and rule["missing"] == 1.0 and rule["tool_failure"] == 1.0,
            "recovery rule should solve every test task")
    _expect(rule["clean_actions"] == 3.0, "rule should take 3 actions on clean tasks")
    _expect(rule["missing_actions"] == 5.0, "rule should take 5 actions on missing-input tasks")
    _expect(rule["tool_failure_actions"] == 5.0, "rule should take 5 actions on tool failures")

    table = load_table(ROOT / "checkpoints" / "qtable.json")
    learned = _completion(test, QPolicy(table))
    _expect(learned["clean"] == 1.0 and learned["missing"] == 1.0 and learned["tool_failure"] == 1.0,
            "loaded Q-table should solve every test task")
    _expect(learned["clean_actions"] == 3.0, "Q-learning should match the rule on clean tasks")
    _expect(learned["tool_failure_actions"] == 5.0, "Q-learning should match the rule on tool failures")
    print("self-check passed")
    print("fixed", {k: round(v, 4) for k, v in fixed.items()})
    print("rule", {k: round(v, 4) for k, v in rule.items()})
    print("qlearning", {k: round(v, 4) for k, v in learned.items()})


if __name__ == "__main__":
    sys.exit(main())
