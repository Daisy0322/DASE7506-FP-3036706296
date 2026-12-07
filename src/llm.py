"""Greedy Qwen3-0.6B planner and request parser."""

from __future__ import annotations

import json
import re

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

from src.config import MAX_NEW_TOKENS, MODEL_ID, TORCH_THREADS
from src.prompts import PARSER_SYSTEM, PLANNER_SYSTEM, parser_user, planner_user

ACTION_RE = re.compile(
    r"fetch_record|fetch_history|run_compute|check|retry|stop"
)


def parse_action(text: str) -> str | None:
    body = text
    if "</think>" in text:
        body = text.split("</think>", 1)[1]
    first_line = body.strip().splitlines()[0].strip() if body.strip() else ""
    token = first_line.strip("`").strip(".").strip().lower()
    if token in {
        "fetch_record",
        "fetch_history",
        "run_compute",
        "check",
        "retry",
        "stop",
    }:
        return token
    match = ACTION_RE.search(body)
    if match:
        return match.group(0)
    return None


def parse_spec(text: str) -> dict | None:
    body = text
    if "</think>" in text:
        body = text.split("</think>", 1)[1]
    match = re.search(r"\{.*\}", body, flags=re.DOTALL)
    if match is None:
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if match is None:
        return None
    try:
        payload = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    if not isinstance(payload, dict):
        return None
    if not {"item", "horizon", "budget"} <= set(payload):
        return None
    try:
        horizon = int(payload["horizon"])
        budget = int(payload["budget"])
    except (TypeError, ValueError):
        return None
    return {
        "item": str(payload["item"]).strip().lower(),
        "horizon": horizon,
        "budget": budget,
    }


class QwenAgent:
    def __init__(self, model_path: str, device: str):
        torch.set_num_threads(TORCH_THREADS)
        self.device = device
        self.model_path = model_path
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        dtype = torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=dtype,
        )
        self.model.to(device)
        self.model.eval()
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.generation = GenerationConfig(
            do_sample=False,
            max_new_tokens=MAX_NEW_TOKENS,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
            bos_token_id=self.model.config.bos_token_id,
        )

    def _generate(self, system: str, user: str) -> str:
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        inputs = self.tokenizer(prompt, return_tensors="pt")
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        with torch.no_grad():
            output = self.model.generate(
                **inputs,
                generation_config=self.generation,
                use_model_defaults=False,
            )
        new_tokens = output[0, inputs["input_ids"].shape[1] :]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True)

    def choose(self, obs: dict) -> tuple[str, str]:
        raw = self._generate(PLANNER_SYSTEM, planner_user(obs))
        action = parse_action(raw)
        return (action if action is not None else "invalid"), raw

    def parse_request(self, request: str) -> tuple[dict | None, str]:
        raw = self._generate(PARSER_SYSTEM, parser_user(request))
        return parse_spec(raw), raw

    @property
    def model_id(self) -> str:
        return MODEL_ID
