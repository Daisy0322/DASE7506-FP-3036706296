"""Deterministic synthetic replenishment tasks."""

from __future__ import annotations

import json
import random
from pathlib import Path

from src.config import (
    BUDGETS,
    HORIZONS,
    ITEMS,
    N_PER_SCENARIO_DEV,
    N_PER_SCENARIO_TEST,
    N_PER_SCENARIO_TRAIN,
    SCENARIOS,
    SEED_DEV,
    SEED_TEST,
    SEED_TRAIN,
)


def suggested_quantity(task: dict) -> int:
    demand = sum(int(v) for v in task["history"])
    raw = max(0, demand - int(task["stock"]))
    return min(raw, int(task["budget"]))


def _one(rng: random.Random, split: str, scenario: str, index: int) -> dict:
    item = ITEMS[rng.randrange(len(ITEMS))]
    horizon = HORIZONS[rng.randrange(len(HORIZONS))]
    budget = BUDGETS[rng.randrange(len(BUDGETS))]
    stock = rng.randint(0, 30)
    history = [rng.randint(1, 9) for _ in range(4)]
    task = {
        "task_id": f"{split}-{scenario}-{index:03d}",
        "split": split,
        "scenario": scenario,
        "item": item,
        "horizon": horizon,
        "budget": budget,
        "stock": stock,
        "history": history,
        "request": (
            f"Prepare a replenishment suggestion for {item} over the next "
            f"{horizon} days. The order must stay within budget {budget}."
        ),
    }
    task["gold_quantity"] = suggested_quantity(task)
    return task


def build_split(split: str, n_per_scenario: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    tasks = []
    for scenario in SCENARIOS:
        for index in range(n_per_scenario):
            tasks.append(_one(rng, split, scenario, index))
    rng.shuffle(tasks)
    return tasks


def write_tasks(root: Path) -> dict[str, list[dict]]:
    root.mkdir(parents=True, exist_ok=True)
    splits = {
        "train": build_split("train", N_PER_SCENARIO_TRAIN, SEED_TRAIN),
        "dev": build_split("dev", N_PER_SCENARIO_DEV, SEED_DEV),
        "test": build_split("test", N_PER_SCENARIO_TEST, SEED_TEST),
    }
    for name, tasks in splits.items():
        path = root / f"{name}.json"
        path.write_text(json.dumps(tasks, indent=2) + "\n", encoding="utf-8")
    return splits


def load_tasks(root: Path, split: str) -> list[dict]:
    return json.loads((root / f"{split}.json").read_text(encoding="utf-8"))
