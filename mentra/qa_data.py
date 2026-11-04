"""Small diagnostic curriculum: retrieve who acted or what action was taken.

The train/validation/test sets are disjoint by complete source sentence,
not by vocabulary, actors, or actions. This is intentionally an easy benchmark.
"""

from dataclasses import dataclass
import random

from .language_data import ACTIONS, ACTORS

SKILLS = ("who", "action")


@dataclass(frozen=True)
class QAExample:
    prompt: str
    answer: str
    skill: str
    sentence: str


def examples(seed: int = 1327) -> dict[str, dict[str, list[QAExample]]]:
    pairs = [(actor, action) for actor in ACTORS for action in ACTIONS]
    random.Random(seed).shuffle(pairs)
    train_end = round(len(pairs) * 0.75)
    val_end = round(len(pairs) * 0.875)
    result = {}
    for name, subset in (("train", pairs[:train_end]), ("val", pairs[train_end:val_end]), ("test", pairs[val_end:])):
        result[name] = {skill: [] for skill in SKILLS}
        for actor, action in subset:
            sentence = f"{actor} {action}."
            for skill in SKILLS:
                question = "Who?" if skill == "who" else "Action?"
                answer = actor if skill == "who" else action
                prompt = f"{sentence}\n{question} "
                assert len((prompt + answer + "\n").encode("utf-8")) <= 64
                result[name][skill].append(QAExample(prompt, answer, skill, sentence))
    for s1, s2 in (("train", "val"), ("train", "test"), ("val", "test")):
        assert {e.sentence for e in result[s1]["who"]}.isdisjoint(
            {e.sentence for e in result[s2]["who"]}
        )
    return result
