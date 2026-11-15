"""Stable exercise interface to the authoritative native V2 neural student."""
from __future__ import annotations

from dataclasses import replace

from ..inference.language import sample
from ..training.session import Session


def problem_prompt(problem: str, assistance: str = "") -> str:
    """Only caller-authorized text enters inference; labels are never arguments."""
    return f"Problem:\n{problem}\n" + (f"Guidance:\n{assistance}\n" if assistance else "") + "Answer:\n"


class Student:
    """One native Session, continued without resetting model weights."""

    def __init__(self, options, tokenizer, *, origin: dict | None = None,
                 exact: bool = False, optimizer_policy: str = "reset"):
        if optimizer_policy not in {"reset", "continue"}:
            raise ValueError("optimizer_policy must be reset or continue")
        if optimizer_policy == "continue" and origin is None:
            raise ValueError("optimizer continuation requires a checkpoint")
        if origin and origin["config"]["profile"] != "experiment":
            # Keep the locked native configuration, not a substitute small student.
            options = replace(options, model=origin["config"])
        self.session = Session(options, tokenizer, origin=origin, exact=exact,
                               carry=bool(origin) and optimizer_policy == "continue")

    @property
    def model(self):
        return self.session.model

    @property
    def tokenizer(self):
        return self.session.tokenizer

    def respond(self, problem: str, *, assistance: str = "", limit: int = 32) -> dict:
        prompt = problem_prompt(problem, assistance)
        if len(self.tokenizer.encode(prompt)) + 1 > self.model.cfg.context_size:
            raise ValueError("exercise prompt exceeds student context; no silent truncation")
        return sample(self.model, self.tokenizer, prompt, max_new_tokens=limit, greedy=True)
