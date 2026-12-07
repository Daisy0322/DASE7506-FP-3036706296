"""Run one controller on one task."""

from __future__ import annotations

from src.env import ExecutionEnv


def run_episode(task: dict, choose) -> dict:
    env = ExecutionEnv(task)
    obs = env.reset()
    trace = []
    while not env.done:
        action, raw = choose(obs)
        next_obs, reward, _done, info = env.step(action)
        trace.append(
            {
                "step": len(trace),
                "action": info["action"],
                "raw": raw,
                "reward": round(reward, 4),
                "message": next_obs["last_message"],
                "compute_status": next_obs["compute_status"],
                "check_status": next_obs["check_status"],
            }
        )
        obs = next_obs
    return {
        "task_id": task["task_id"],
        "scenario": task["scenario"],
        "success": bool(env.success),
        "actions": env.steps_taken,
        "invalid_actions": env.invalid_actions,
        "return": round(env.return_, 4),
        "trace": trace,
    }
