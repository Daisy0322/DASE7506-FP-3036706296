"""Small fully observed execution environment.

The hidden disturbance is the scenario. Observations expose tool outcomes,
not the scenario name. A task succeeds only when the agent stops after the
checker has accepted the external tool's quantity.
"""

from __future__ import annotations

from src.config import ACTIONS, MAX_STEPS, STEP_COST, SUCCESS_REWARD
from src.tasks import suggested_quantity


class ExecutionEnv:
    def __init__(self, task: dict):
        self.task = task
        self.done = False
        self.success = False
        self.steps_taken = 0
        self.invalid_actions = 0
        self.return_ = 0.0
        self.has_record = False
        self.has_history = False
        self.compute_status = "none"
        self.check_status = "none"
        self.retries = 0
        self.fail_budget = 0
        self.pending_tool_failure = False
        self.quantity = None
        self.last_message = ""

    def reset(self) -> dict:
        scenario = self.task["scenario"]
        loaded = scenario != "missing"
        self.done = False
        self.success = False
        self.steps_taken = 0
        self.invalid_actions = 0
        self.return_ = 0.0
        self.has_record = loaded
        self.has_history = loaded
        self.compute_status = "none"
        self.check_status = "none"
        self.retries = 0
        self.fail_budget = 1 if scenario == "tool_failure" else 0
        self.pending_tool_failure = False
        self.quantity = None
        self.last_message = ""
        return self.observation()

    def observation(self) -> dict:
        return {
            "has_record": int(self.has_record),
            "has_history": int(self.has_history),
            "compute_status": self.compute_status,
            "check_status": self.check_status,
            "retries": self.retries,
            "step": self.steps_taken,
            "max_steps": MAX_STEPS,
            "last_message": self.last_message,
            "item": self.task["item"],
            "horizon": int(self.task["horizon"]),
            "budget": int(self.task["budget"]),
            "computed_quantity": self.quantity,
        }

    def step(self, action: str) -> tuple[dict, float, bool, dict]:
        if self.done:
            raise RuntimeError("episode already finished")
        known = action in ACTIONS
        if not known:
            self.invalid_actions += 1
            self.last_message = "unrecognized action"
        else:
            self._apply(action)
        self.steps_taken += 1
        reward = -STEP_COST
        stop_now = action == "stop" or self.steps_taken >= MAX_STEPS
        if stop_now:
            self.done = True
            if action == "stop" and self.check_status == "ok":
                self.success = True
                reward += SUCCESS_REWARD
        self.return_ += reward
        info = {
            "success": self.success,
            "invalid": not known,
            "action": action if known else "invalid",
        }
        return self.observation(), reward, self.done, info

    def _apply(self, action: str) -> None:
        if action == "fetch_record":
            self.has_record = True
            self.last_message = "record loaded"
        elif action == "fetch_history":
            self.has_history = True
            self.last_message = "history loaded"
        elif action == "run_compute":
            self._compute()
        elif action == "retry":
            self.retries += 1
            if self.pending_tool_failure and self.fail_budget > 0:
                self.fail_budget -= 1
                self.pending_tool_failure = False
                self.last_message = "retry accepted"
            else:
                self.last_message = "retry had no effect"
        elif action == "check":
            expected = suggested_quantity(self.task)
            if (
                self.compute_status == "ok"
                and self.quantity is not None
                and int(self.quantity) == expected
                and 0 <= int(self.quantity) <= int(self.task["budget"])
            ):
                self.check_status = "ok"
                self.last_message = "check passed"
            else:
                self.check_status = "fail"
                self.last_message = "check failed"
        elif action == "stop":
            self.last_message = "stopped"

    def _compute(self) -> None:
        if not self.has_record or not self.has_history:
            self.compute_status = "fail"
            self.quantity = None
            self.check_status = "none"
            self.pending_tool_failure = False
            self.last_message = "missing input"
            return
        if self.fail_budget > 0:
            self.compute_status = "fail"
            self.quantity = None
            self.check_status = "none"
            self.pending_tool_failure = True
            self.last_message = "tool failure"
            return
        self.pending_tool_failure = False
        self.compute_status = "ok"
        self.quantity = suggested_quantity(self.task)
        self.check_status = "none"
        self.last_message = "compute ok"
