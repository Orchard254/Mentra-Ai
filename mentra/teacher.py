"""Teacher planning interfaces for Mentra's bounded V0.3 curriculum.

A local deterministic controller makes tests reproducible. An optional
OpenAI-chat-completions-compatible planner allows a larger language model to
choose the next lesson *without ever receiving the final test set*. Both
planners may choose only verified skills; neither may overwrite test answers.
"""

from dataclasses import dataclass
import json
import os
from typing import Protocol
from urllib import request
from urllib.parse import urlparse

from .qa_data import SKILLS


@dataclass(frozen=True)
class LessonPlan:
    skill: str
    rationale: str


class Teacher(Protocol):
    def plan(self, validation_accuracy: dict[str, float]) -> LessonPlan: ...


def validate_scores(validation_accuracy: dict[str, float]) -> None:
    if set(validation_accuracy) != set(SKILLS):
        raise ValueError(f"expected per-skill metrics for {SKILLS}")
    if not all(isinstance(score, (int, float)) and 0 <= score <= 1
               for score in validation_accuracy.values()):
        raise ValueError("scores must lie within [0, 1]")


class LocalDiagnosticTeacher:
    """Prioritize the weakest validation exact-match accuracy; tie by skill order."""

    def plan(self, validation_accuracy: dict[str, float]) -> LessonPlan:
        validate_scores(validation_accuracy)
        chosen = min(SKILLS, key=lambda skill: validation_accuracy[skill])
        return LessonPlan(chosen, f"Lowest validation exact-match accuracy: {validation_accuracy[chosen]:.3f}")


class ChatCompletionsTeacher:
    """Optional planner for a permissioned OpenAI-compatible teacher endpoint.

    Only aggregate validation scores go to the remote model. Raw evaluation
    prompts/answers and held-out test data never leave this process. Lesson
    examples themselves come from local training-only templates and are
    verified by the dataset builder, not accepted blindly from the teacher.
    """

    def __init__(self, model: str, endpoint: str, api_key: str | None = None,
                 timeout: int = 30):
        if not model:
            raise ValueError("teacher model name is required")
        parsed = urlparse(endpoint)
        if parsed.scheme != "https" and not (parsed.scheme == "http" and parsed.hostname in ("localhost", "127.0.0.1")):
            raise ValueError("teacher endpoint must use HTTPS (HTTP allowed only on localhost)")
        if not parsed.netloc:
            raise ValueError("teacher endpoint URL missing hostname")
        if timeout <= 0:
            raise ValueError("timeout must be positive")
        self.model = model
        self.endpoint = endpoint
        self.api_key = api_key or os.getenv("MENTRA_TEACHER_API_KEY")
        self.timeout = timeout

    def plan(self, validation_accuracy: dict[str, float]) -> LessonPlan:
        validate_scores(validation_accuracy)
        if not self.api_key:
            raise ValueError("MENTRA_TEACHER_API_KEY is required for a remote teacher")
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": (
                    "You are the Mentra curriculum planner. Pick exactly one skill from "
                    "['who','action'] for the next training lesson based on validation "
                    "accuracy. Prefer the weaker skill, respecting earlier skills. "
                    "Return ONLY a JSON object with keys 'skill' and 'rationale'. "
                    "Do not invent other skills or request raw evaluation data."
                )},
                {"role": "user", "content": json.dumps({"validation_exact_match": validation_accuracy})},
            ],
            "temperature": 0,
        }
        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"}
        req = request.Request(self.endpoint, data=json.dumps(payload).encode("utf-8"), headers=headers)
        with request.urlopen(req, timeout=self.timeout) as response:
            envelope = json.load(response)
        try:
            body = envelope["choices"][0]["message"]["content"]
            decision = json.loads(body)
            skill = decision["skill"]
            rationale = decision["rationale"]
        except (KeyError, IndexError, TypeError, json.JSONDecodeError) as exc:
            raise ValueError("teacher returned malformed JSON lesson decision") from exc
        if skill not in SKILLS or not isinstance(rationale, str) or not rationale.strip():
            raise ValueError("teacher returned an invalid skill or rationale")
        return LessonPlan(skill, rationale[:300])
