"""Prepare data, train the Q-table, and evaluate every controller."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from pathlib import Path

import torch

from src.config import MODEL_ID, PARSER_PROMPT_ID, PROMPT_ID, TORCH_THREADS
from src.metrics import latex_rows, summarize
from src.policies import SYMBOLIC, QPolicy, recovery_rule
from src.qlearning import load_table, save_table, train
from src.rollout import run_episode
from src.tasks import load_tasks, write_tasks

ROOT = Path(__file__).resolve().parents[1]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _choose_symbolic(policy):
    def choose(obs, policy=policy):
        return policy(obs), None

    return choose


def _examples(records: list[dict]) -> list[dict]:
    picked = []
    seen = set()
    for record in records:
        if record["scenario"] in seen:
            continue
        seen.add(record["scenario"])
        copied = dict(record)
        if record["scenario"] != "tool_failure":
            copied["trace"] = [
                {key: step[key] for key in ("step", "action", "message")}
                for step in record["trace"]
            ]
        picked.append(copied)
        if len(seen) == 3:
            break
    return picked


def _item_contained(spec: dict | None, task: dict) -> bool:
    if spec is None:
        return False
    words = str(spec["item"]).lower().replace(",", " ").split()
    return task["item"] in words


def _parser_accuracy(agent, tasks: list[dict]) -> dict:
    exact = 0
    contained = 0
    horizon_budget = 0
    rows = []
    for index, task in enumerate(tasks):
        spec, raw = agent.parse_request(task["request"])
        fields_ok = (
            spec is not None
            and spec["horizon"] == int(task["horizon"])
            and spec["budget"] == int(task["budget"])
        )
        ok = fields_ok and spec["item"] == task["item"]
        contained_ok = fields_ok and _item_contained(spec, task)
        exact += int(ok)
        contained += int(contained_ok)
        horizon_budget += int(fields_ok)
        if index < 3:
            rows.append({"task_id": task["task_id"], "ok": ok, "raw": raw, "spec": spec})
        if (index + 1) % 20 == 0:
            print(f"parser {index + 1}/{len(tasks)}", flush=True)
    n = len(tasks)
    return {
        "n": n,
        "exact_match": exact / n if n else 0.0,
        "item_contained_match": contained / n if n else 0.0,
        "horizon_budget_match": horizon_budget / n if n else 0.0,
        "prompt_id": PARSER_PROMPT_ID,
        "examples": rows,
    }


def _llm_records(agent, tasks: list[dict], label: str) -> tuple[list[dict], dict]:
    records = []
    agreement = 0
    decisions = 0
    counts: dict[str, int] = {}
    for index, task in enumerate(tasks):
        agreed = {"n": 0, "hit": 0}

        def choose(obs, agent=agent, agreed=agreed):
            action, raw = agent.choose(obs)
            gold = recovery_rule(obs)
            agreed["n"] += 1
            agreed["hit"] += int(action == gold)
            return action, raw

        record = run_episode(task, choose)
        agreement += agreed["hit"]
        decisions += agreed["n"]
        for step in record["trace"]:
            counts[step["action"]] = counts.get(step["action"], 0) + 1
        records.append(record)
        if (index + 1) % 10 == 0:
            done = sum(row["success"] for row in records)
            print(f"{label} {index + 1}/{len(tasks)} success {done}", flush=True)
    extra = {
        "rule_agreement": agreement / decisions if decisions else 0.0,
        "decisions": decisions,
        "action_counts": counts,
    }
    return records, extra


def evaluate(model_path: str, device: str, skip_llm: bool) -> dict:
    data_dir = ROOT / "data"
    write_tasks(data_dir)
    train_tasks = load_tasks(data_dir, "train")
    test_tasks = load_tasks(data_dir, "test")
    table = train(train_tasks)
    checkpoint = ROOT / "checkpoints" / "qtable.json"
    save_table(table, checkpoint)

    methods = {}
    symbolic = dict(SYMBOLIC)
    symbolic["qlearning"] = QPolicy(table)
    for name, policy in symbolic.items():
        records = [run_episode(task, _choose_symbolic(policy)) for task in test_tasks]
        methods[name] = summarize(records)
        methods[name]["examples"] = _examples(records)
        print(name, methods[name]["overall"], flush=True)

    parser = None
    dev_planner = None
    if not skip_llm:
        from src.llm import QwenAgent

        agent = QwenAgent(model_path, device)
        dev_tasks = load_tasks(data_dir, "dev")
        dev_records, dev_extra = _llm_records(agent, dev_tasks, "dev-llm")
        dev_planner = summarize(dev_records)
        dev_planner.update(dev_extra)
        print("dev-llm", dev_planner["overall"], dev_extra, flush=True)
        records, extra = _llm_records(agent, test_tasks, "llm")
        methods["llm"] = summarize(records)
        methods["llm"].update(extra)
        methods["llm"]["examples"] = _examples(records)
        print("llm", methods["llm"]["overall"], extra, flush=True)
        parser = _parser_accuracy(agent, test_tasks)
        print("parser", parser["exact_match"], flush=True)

    result = {
        "protocol": "dase7506-fp-exec-v1",
        "model_id": MODEL_ID,
        "model_path": model_path,
        "prompt_id": PROMPT_ID,
        "device": device,
        "torch_threads": TORCH_THREADS,
        "torch": torch.__version__,
        "python": platform.python_version(),
        "qtable_sha256": _sha256(checkpoint),
        "test_size": len(test_tasks),
        "methods": {
            name: {
                "overall": summary["overall"],
                "by_scenario": summary["by_scenario"],
            }
            for name, summary in methods.items()
        },
        "examples": {name: summary["examples"] for name, summary in methods.items()},
        "llm_diagnostics": {
            "rule_agreement": methods["llm"].get("rule_agreement") if "llm" in methods else None,
            "action_counts": methods["llm"].get("action_counts") if "llm" in methods else None,
        },
        "dev_planner": None
        if dev_planner is None
        else {
            "overall": dev_planner["overall"],
            "by_scenario": dev_planner["by_scenario"],
            "rule_agreement": dev_planner["rule_agreement"],
            "action_counts": dev_planner["action_counts"],
        },
        "parser": parser,
    }
    out = ROOT / "results" / "main_results.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    tex = ROOT / "report" / "results_rows.tex"
    tex.write_text(latex_rows(result["methods"]), encoding="utf-8")
    print(f"wrote {out}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce the DASE7506 main result.")
    parser.add_argument("--model", default=MODEL_ID, help="Local model directory or Hub id")
    parser.add_argument("--device", default="cpu", choices=("cpu", "mps"))
    parser.add_argument("--skip-llm", action="store_true")
    args = parser.parse_args()
    evaluate(args.model, args.device, args.skip_llm)


if __name__ == "__main__":
    sys.exit(main())
