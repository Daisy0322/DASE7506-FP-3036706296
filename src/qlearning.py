"""Tabular Q-learning over the public execution state."""

from __future__ import annotations

import json
import random
from pathlib import Path

from src.config import (
    ACTIONS,
    QL_ALPHA,
    QL_EPOCHS,
    QL_EPS_END,
    QL_GAMMA,
    QL_INIT,
    SEED_QLEARNING,
)
from src.env import ExecutionEnv
from src.policies import argmax, state_key


def train(tasks: list[dict], seed: int = SEED_QLEARNING) -> dict[str, list[float]]:
    rng = random.Random(seed)
    table: dict[str, list[float]] = {}
    n_epochs = QL_EPOCHS
    for epoch in range(n_epochs):
        if n_epochs == 1:
            epsilon = QL_EPS_END
        else:
            epsilon = max(
                QL_EPS_END,
                1.0 - epoch / (n_epochs - 1) * (1.0 - QL_EPS_END),
            )
        order = list(tasks)
        rng.shuffle(order)
        for task in order:
            _update_episode(table, task, rng, epsilon)
    return table


def _values(table: dict[str, list[float]], key: str) -> list[float]:
    values = table.get(key)
    if values is None:
        values = [QL_INIT] * len(ACTIONS)
        table[key] = values
    return values


def _update_episode(table, task, rng: random.Random, epsilon: float) -> None:
    env = ExecutionEnv(task)
    obs = env.reset()
    while not env.done:
        key = state_key(obs)
        values = _values(table, key)
        if rng.random() < epsilon:
            action_index = rng.randrange(len(ACTIONS))
        else:
            action_index = argmax(values)
        next_obs, reward, done, _info = env.step(ACTIONS[action_index])
        if done:
            target = reward
        else:
            next_values = _values(table, state_key(next_obs))
            target = reward + QL_GAMMA * max(next_values)
        current = values[action_index]
        values[action_index] = current + QL_ALPHA * (target - current)
        obs = next_obs


def save_table(table: dict[str, list[float]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "algorithm": "tabular-q-learning",
        "alpha": QL_ALPHA,
        "gamma": QL_GAMMA,
        "init": QL_INIT,
        "epochs": QL_EPOCHS,
        "epsilon_end": QL_EPS_END,
        "seed": SEED_QLEARNING,
        "actions": list(ACTIONS),
        "q": table,
    }
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def load_table(path: Path) -> dict[str, list[float]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return {key: [float(v) for v in values] for key, values in payload["q"].items()}
