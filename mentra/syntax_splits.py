"""M0 split helper for a future V0.7 matched fixed-vs-varied syntax pilot.

This module prepares *research-data structure* only.  It does not train a
model, promote a checkpoint, or expose or generate a protected final test.

The helper returns only ``train`` and ``val`` splits.  A final held-out
family/seed is deliberately outside this helper's control: the evaluator must
supply, coordinate, and use it independently.

Important limits:
* Generated actor/action lexemes are disjoint between the returned train and
  validation splits only.
* They are not automatically disjoint from V0.5, V0.6, copy, QA, or other older
  corpora.  Pass ``excluded_lexemes`` when an experiment requires that, or
  coordinate lexeme pools externally.
* This module is an engineering control.  It must not be treated as a secrecy
  guarantee or as validation of an independently selected final benchmark.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Iterable


ALPHABET = "abcdefghi"
SKILLS = ("who", "action")
TRAINER_MAX_ENCODED_BYTES = 65

STRUCTURE_FAMILIES = {
    "active": lambda actor, action: f"{actor} {action}.",
    "reversed": lambda actor, action: f"{action} {actor}.",
    "colon": lambda actor, action: f"{actor}: {action}.",
    "arrow": lambda actor, action: f"{actor} -> {action}.",
    "labeled": lambda actor, action: f"actor {actor}; action {action}.",
    "compact": lambda actor, action: f"{action} by {actor}.",
}

DEFAULT_TRAIN_FAMILIES = ("active", "labeled")
DEFAULT_VALIDATION_FAMILIES = ("reversed", "arrow")


@dataclass(frozen=True)
class SyntaxExample:
    prompt: str
    answer: str
    skill: str
    sentence: str
    structure_family: str
    actor: str
    action: str

    @property
    def structure(self) -> str:
        return self.structure_family


def _as_tuple(values: Iterable[str] | None, *, field_name: str) -> tuple[str, ...]:
    if values is None:
        return ()
    if isinstance(values, str):
        raise ValueError(f"{field_name} must be an iterable of family names, not a string")
    result = tuple(dict.fromkeys(str(value) for value in values))
    if not result:
        raise ValueError(f"{field_name} must not be empty")
    return result


def _unique_words(seed: int, count: int, excluded: set[str]) -> list[str]:
    if count < 1:
        raise ValueError("requested word count must be positive")
    population = [a + b + c for a in ALPHABET for b in ALPHABET for c in ALPHABET]
    population += [a + b + c + d for a in ALPHABET for b in ALPHABET
                   for c in ALPHABET for d in ALPHABET]
    population = [word for word in population if word not in excluded]
    if count > len(population):
        raise ValueError("requested more unique words than are available")
    rng = random.Random(seed)
    rng.shuffle(population)
    return population[:count]


def _validate_positive_int(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def make_syntax_splits(
    seed: int = 707,
    train_families: Iterable[str] | None = None,
    validation_families: Iterable[str] | None = None,
    train_terms: int = 120,
    validation_terms: int = 40,
    train_examples_per_family: int = 40,
    validation_examples_per_family: int = 20,
    lexical_seed: int | None = None,
    context_size: int = 64,
    max_encoded_bytes: int | None = None,
    reserved_final_seed: int | None = None,
    reserved_final_families: Iterable[str] | None = None,
    excluded_lexemes: Iterable[str] | None = None,
) -> dict[str, dict[str, list[SyntaxExample]]]:
    """Build disjoint train/validation syntax splits.

    Only ``train`` and ``val`` are returned.  The final family/seed is never
    generated here; it must be supplied separately by the evaluator.

    ``context_size`` accounts for the model context window.  The returned
    examples never exceed either that window or the trainer's hard cap of
    65 encoded bytes (``len(prompt + answer + "\\n")``).
    """
    seed = _validate_positive_int("seed", seed)
    train_terms = _validate_positive_int("train_terms", train_terms)
    validation_terms = _validate_positive_int("validation_terms", validation_terms)
    train_examples_per_family = _validate_positive_int(
        "train_examples_per_family", train_examples_per_family
    )
    validation_examples_per_family = _validate_positive_int(
        "validation_examples_per_family", validation_examples_per_family
    )
    if isinstance(context_size, bool) or not isinstance(context_size, int) or context_size < 1:
        raise ValueError("context_size must be a positive integer")
    if lexical_seed is None:
        lexical_seed = seed + 100003
    elif isinstance(lexical_seed, bool) or not isinstance(lexical_seed, int):
        raise ValueError("lexical_seed must be an integer")

    if max_encoded_bytes is None:
        max_encoded_bytes = TRAINER_MAX_ENCODED_BYTES
    if (isinstance(max_encoded_bytes, bool)
            or not isinstance(max_encoded_bytes, int)
            or not 1 <= max_encoded_bytes <= TRAINER_MAX_ENCODED_BYTES):
        raise ValueError(
            f"max_encoded_bytes must be 1..{TRAINER_MAX_ENCODED_BYTES}"
        )
    # The trainer's own contract is a 65-byte hard cap; the model context
    # window may only make that cap stricter.
    limit = min(context_size + 1, max_encoded_bytes)

    if train_families is None:
        train_families = DEFAULT_TRAIN_FAMILIES
    if validation_families is None:
        validation_families = DEFAULT_VALIDATION_FAMILIES
    train_family_tuple = _as_tuple(train_families, field_name="train_families")
    validation_family_tuple = _as_tuple(
        validation_families, field_name="validation_families"
    )
    unknown = (set(train_family_tuple) | set(validation_family_tuple)) - set(STRUCTURE_FAMILIES)
    if unknown:
        raise ValueError(f"unknown structure families: {sorted(unknown)}")
    if set(train_family_tuple) & set(validation_family_tuple):
        raise ValueError("train and validation structure families must be disjoint")

    if excluded_lexemes is None:
        excluded = set()
    else:
        excluded = {str(word) for word in excluded_lexemes}
    # The excluded set is user-controlled; no automatic recovery or secrecy
    # is attempted for lexemes that were not named here.
    if reserved_final_seed is not None:
        if isinstance(reserved_final_seed, bool) or not isinstance(reserved_final_seed, int):
            raise ValueError("reserved_final_seed must be an integer")
        if reserved_final_seed in (seed, lexical_seed):
            raise ValueError("reserved final seed must differ from generation seeds")

    if reserved_final_families in (None, (), []):
        final_family_tuple = ()
    else:
        final_family_tuple = _as_tuple(
            reserved_final_families, field_name="reserved_final_families"
        )
    if final_family_tuple:
        unknown_final = set(final_family_tuple) - set(STRUCTURE_FAMILIES)
        if unknown_final:
            raise ValueError(f"unknown reserved final families: {sorted(unknown_final)}")
        generated_families = set(train_family_tuple) | set(validation_family_tuple)
        if set(final_family_tuple) & generated_families:
            raise ValueError(
                "reserved final families must be disjoint from generated families"
            )

    total_lexemes = 2 * (train_terms + validation_terms)
    lexemes = _unique_words(lexical_seed, total_lexemes, excluded)
    position = 0
    train_actors = lexemes[position:position + train_terms]
    position += train_terms
    train_actions = lexemes[position:position + train_terms]
    position += train_terms
    validation_actors = lexemes[position:position + validation_terms]
    position += validation_terms
    validation_actions = lexemes[position:position + validation_terms]
    position += validation_terms

    def build(
        families: tuple[str, ...],
        actors: tuple[str, ...],
        actions: tuple[str, ...],
        examples_per_family: int,
        rng_seed: int,
    ) -> dict[str, list[SyntaxExample]]:
        rows = {"who": [], "action": []}
        rng = random.Random(rng_seed)
        for family_name in families:
            render = STRUCTURE_FAMILIES[family_name]
            for index in range(examples_per_family):
                actor_index = (index * 17 + index // max(1, len(actors))) % len(actors)
                action_index = (index * 31 + index // max(1, len(actions))) % len(actions)
                actor = actors[actor_index]
                action = actions[action_index]
                sentence = render(actor, action)
                for skill in SKILLS:
                    question = "Who?" if skill == "who" else "Action?"
                    answer = actor if skill == "who" else action
                    prompt = f"{sentence}\n{question} "
                    full = prompt + answer + "\n"
                    encoded = len(_encode(full))
                    if encoded > limit:
                        raise ValueError(
                            f"example does not fit model context "
                            f"({encoded} > {limit} encoded bytes)"
                        )
                    rows[skill].append(
                        SyntaxExample(
                            prompt=prompt,
                            answer=answer,
                            skill=skill,
                            sentence=sentence,
                            structure_family=family_name,
                            actor=actor,
                            action=action,
                        )
                    )
        return rows

    result = {
        "train": build(
            train_family_tuple,
            tuple(train_actors),
            tuple(train_actions),
            train_examples_per_family,
            seed + 11,
        ),
        "val": build(
            validation_family_tuple,
            tuple(validation_actors),
            tuple(validation_actions),
            validation_examples_per_family,
            seed + 23,
        ),
    }

    # Final structural and lexical disjointness checks.
    train_family_set = {example.structure_family
                        for rows in result["train"].values() for example in rows}
    validation_family_set = {example.structure_family
                            for rows in result["val"].values() for example in rows}
    if train_family_set != set(train_family_tuple):
        raise AssertionError("train family mismatch")
    if validation_family_set != set(validation_family_tuple):
        raise AssertionError("validation family mismatch")
    if not train_family_set.isdisjoint(validation_family_set):
        raise AssertionError("train/validation family collision")
    train_actors_set = {example.actor for rows in result["train"].values() for example in rows}
    validation_actors_set = {example.actor for rows in result["val"].values() for example in rows}
    train_actions_set = {example.action for rows in result["train"].values() for example in rows}
    validation_actions_set = {example.action for rows in result["val"].values() for example in rows}
    if not train_actors_set.isdisjoint(validation_actors_set):
        raise AssertionError("actor split collision")
    if not train_actions_set.isdisjoint(validation_actions_set):
        raise AssertionError("action split collision")
    if not train_actors_set.isdisjoint(train_actions_set):
        raise AssertionError("actor/action collision in train")
    if not validation_actors_set.isdisjoint(validation_actions_set):
        raise AssertionError("actor/action collision in validation")
    if not train_actors_set.isdisjoint(validation_actions_set):
        raise AssertionError("actor/action cross-split collision")
    if not train_actions_set.isdisjoint(validation_actors_set):
        raise AssertionError("action/actor cross-split collision")

    # Excluded lexemes must truly be absent.
    all_train_lexemes = train_actors_set | train_actions_set
    all_validation_lexemes = validation_actors_set | validation_actions_set
    if all_train_lexemes & excluded or all_validation_lexemes & excluded:
        raise AssertionError("excluded lexeme leaked into generated split")

    return result


def _encode(text: str) -> list[int]:
    return list(text.encode("utf-8"))
