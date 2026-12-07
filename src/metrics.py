"""Aggregate episode records into the main table."""

from __future__ import annotations

from src.config import SCENARIOS


def _mean(values: list[float]) -> float:
    if not values:
        return 0.0
    return sum(values) / len(values)


def summarize(records: list[dict]) -> dict:
    def block(rows: list[dict]) -> dict:
        return {
            "n": len(rows),
            "completion": _mean([1.0 if row["success"] else 0.0 for row in rows]),
            "mean_actions": _mean([row["actions"] for row in rows]),
            "mean_return": _mean([row["return"] for row in rows]),
            "invalid_action_rate": _mean(
                [
                    (row["invalid_actions"] / row["actions"]) if row["actions"] else 0.0
                    for row in rows
                ]
            ),
        }

    by_scenario = {}
    for scenario in SCENARIOS:
        rows = [row for row in records if row["scenario"] == scenario]
        by_scenario[scenario] = block(rows)
    overall = block(records)
    return {"overall": overall, "by_scenario": by_scenario}


def latex_rows(methods: dict[str, dict]) -> str:
    labels = {
        "fixed": "Fixed workflow",
        "rule": "Recovery rule",
        "qlearning": "Q-learning",
        "llm": "Qwen3-0.6B planner",
    }
    lines = []
    for key in ("fixed", "rule", "qlearning", "llm"):
        if key not in methods:
            continue
        summary = methods[key]
        cells = [labels[key]]
        for scenario in SCENARIOS:
            block = summary["by_scenario"][scenario]
            cells.append(f"{100 * block['completion']:.1f}")
        overall = summary["overall"]
        cells.append(f"{100 * overall['completion']:.1f}")
        cells.append(f"{overall['mean_actions']:.2f}")
        cells.append(f"{overall['mean_return']:.3f}")
        lines.append(" & ".join(cells) + r" \\")
    return "\n".join(lines) + "\n"
