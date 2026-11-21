"""Reusable builder for NATURAL novel-noun role exams with hard disjointness guards.

Prior "novel noun" role builders used composed CV syllables. Because the taught
syllables were themselves TRAIN items, those exams were roughly 50% easy and
overstated role transfer. This module builds exams from natural English words
that are code-asserted disjoint from every explicit TRAIN vocabulary constant.

Two question directions are always emitted. The novel noun occupies the ANSWER
slot in both directions, so a positional "always emit the first noun" shortcut
cannot pass and the exam reproduces the 0.00 novel-emission gap documented in
research/VOCAB_GENERALIZATION_MAP.md.

ASSUMPTION (documented, reversible): the brief's patient template names A as
the novel noun and B as a known patient, whose literal answer would be the known
B. Here the novel noun is instead placed in the answer slot of BOTH templates
(a novel agent for the agent question, a novel patient for the patient
question), with the known pool supplying the other operand. This is required for
the exam to be a novel-answer-noun exam in both directions and to give the
expected ~0.00 baseline. Swap the operands in ``build_role_exam`` to get the
literal known-answer variant.

Usage:
    python scripts/novel_exam.py            # regression baseline on accepted student
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

LEDGER = Path("output/academy/ledger")
EXAM_SEED = 20261121
DEFAULT_N = 40

# The eight natural novel nouns actually used in VOCAB_GENERALIZATION_MAP.md.
CORE_NOVEL_NOUNS: tuple[str, ...] = (
    "narwhal", "okapi", "walrus", "lemur", "chameleon", "armadillo",
    "capybara", "porcupine",
)

# The 30 verified natural novel nouns from research/relational-transfer/NOVEL_VOCAB.md.
NOVEL_VOCAB_NOUNS: tuple[str, ...] = (
    "bay", "cello", "fog", "gear", "gem", "hail", "jaw", "jet", "mist", "slate",
    "sword", "wool", "axle", "barrel", "cactus", "cedar", "cinder", "crab",
    "crown", "doll", "frost", "harp", "hinge", "kayak", "badger", "cicada",
    "cliff", "gecko", "harbour", "velvet",
)

# The ONLY permitted novel answer nouns, deduplicated, stable order.
NOVEL_NOUNS: tuple[str, ...] = tuple(dict.fromkeys((*CORE_NOVEL_NOUNS, *NOVEL_VOCAB_NOUNS)))

# Small pool of common semantic_roles nouns; never an answer, only the partner.
DEFAULT_PATIENTS: tuple[str, ...] = (
    "dog", "cat", "teacher", "farmer", "nurse", "baker", "driver", "doctor",
)


def _iter_strings(value: Any) -> Iterable[str]:
    """Yield every string leaf of a nested constant (tuple pairs, dict, list)."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for key, item in value.items():
            yield from _iter_strings(key)
            yield from _iter_strings(item)
    elif isinstance(value, (list, tuple, set, frozenset)):
        for item in value:
            yield from _iter_strings(item)


def _constant(module: Any, *names: str) -> Any:
    """Read the first present constant name from a skill module."""
    for name in names:
        if hasattr(module, name):
            return getattr(module, name)
    raise AttributeError(f"{module.__name__} has none of {names}")


def train_vocabulary() -> frozenset[str]:
    """Casefolded union of every explicit TRAIN vocabulary constant in the skills.

    Constants are read from the skill modules at call time (never hardcoded), so
    a generator change to a TRAIN pool automatically invalidates a stale claim.
    """
    import context_facts
    import greetings_lesson
    import role_generalization
    import semantic_roles
    import surface_form
    import theme_composition
    import transformations
    import word_classes

    sources = (
        _constant(semantic_roles, "NOUNS"),
        _constant(semantic_roles, "VERBS"),
        _constant(role_generalization, "NOUNS"),
        _constant(role_generalization, "EXTRA"),
        _constant(role_generalization, "TRAIN_WORDS"),
        _constant(role_generalization, "DEV_WORDS"),
        _constant(theme_composition, "THEMES"),
        _constant(surface_form, "WORDS"),
        _constant(greetings_lesson, "NAMES_TRAIN"),
        _constant(greetings_lesson, "NAMES_DEV"),
        _constant(context_facts, "PURPOSES"),
        _constant(word_classes, "ADJECTIVES", "ADJ"),
        _constant(word_classes, "ADVERBS", "ADV"),
        _constant(transformations, "VERB_FORMS"),
    )
    words: set[str] = set()
    for source in sources:
        for token in _iter_strings(source):
            cleaned = token.strip().casefold()
            if cleaned:
                words.add(cleaned)
    return frozenset(words)


def naive_singular(word: str) -> str:
    """Naive singularisation used only to widen the disjointness guard."""
    low = word.casefold()
    if low.endswith("ies") and len(low) > 4:
        return word[:-3] + "y"
    if len(low) > 4 and low.endswith(("ches", "shes", "xes", "sses")):
        return word[:-2]
    if low.endswith("s") and not low.endswith("ss") and len(low) > 1:
        return word[:-1]
    return word


def _surface_forms(word: str) -> frozenset[str]:
    """Casefolded lowercase/capitalized/upper/+s/+es/naive-singular forms."""
    return frozenset({
        word.strip().casefold(),
        word.strip().capitalize().casefold(),
        word.strip().upper().casefold(),
        f"{word.strip()}s".casefold(),
        f"{word.strip()}es".casefold(),
        naive_singular(word.strip()).casefold(),
    })


def assert_disjoint(words: Iterable[str]) -> None:
    """Raise AssertionError if any novel form collides with TRAIN vocabulary."""
    train = train_vocabulary()
    collisions = []
    for word in words:
        hits = sorted(_surface_forms(word) & train)
        if hits:
            collisions.append(f"{word!r}: {', '.join(hits)}")
    if collisions:
        raise AssertionError(
            "novel vocabulary collides with TRAIN vocabulary: " + "; ".join(collisions)
        )


def _row(ident: str, text: str, direction: str) -> dict[str, Any]:
    return {
        "id": ident,
        "text": text,
        "answer_prefix": "",
        "split": "development",
        "direction": direction,
        "family": "novel-exam:development:v1",
        "template_family": f"novel-exam:{direction}:v1",
        "provenance": "novel_exam_v1",
        "license": "owner-authorized",
        "consent": "owner-authorized natural novel-noun role diagnostic 2026-11-21",
        "language": "en",
        "stage": "sentences",
        "version": "1.0.0",
        "storage_location": "generated",
        "sha256": hashlib.sha256(text.encode()).hexdigest(),
        "approved": True,
    }


def build_role_exam(
    novel_words: Sequence[str],
    patients: Sequence[str] = DEFAULT_PATIENTS,
    n: int = DEFAULT_N,
    seed: int = EXAM_SEED,
) -> list[dict[str, Any]]:
    """Build n balanced agent/patient role rows with a novel noun as the answer.

    Agent row:  The {novel} chased the {known}. Who chased the {known}? / The {novel}.
    Patient row: The {known} chased the {novel}. Who did the {known} chase? / The {novel}.

    Rows are deterministic for a given seed, deduplicated by normalized text and
    drawn only from NOVEL_NOUNS. The two directions are interleaved by row index.
    """
    if n < 1:
        raise ValueError("n must be positive")
    novel = tuple(dict.fromkeys(w.strip().casefold() for w in novel_words))
    known = tuple(dict.fromkeys(w.strip().casefold() for w in patients))
    if not novel or not known:
        raise ValueError("novel_words and patients must both be non-empty")
    allowed = {w.casefold() for w in NOVEL_NOUNS}
    unknown = sorted(set(novel) - allowed)
    if unknown:
        raise ValueError(f"novel_words must come from NOVEL_NOUNS: {unknown}")
    overlap = sorted(set(novel) & set(known))
    if overlap:
        raise ValueError(f"patients overlap novel answer nouns: {overlap}")

    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    max_attempts = max(1000, n * 200)
    for attempt in range(max_attempts):
        if len(rows) >= n:
            break
        answer = rng.choice(novel)
        partner = rng.choice(known)
        direction = "agent" if len(rows) % 2 == 0 else "patient"
        if direction == "agent":
            agent, patient = answer, partner
            text = f"The {agent} chased the {patient}. Who chased the {patient}?\nThe {agent}."
        else:
            agent, patient = partner, answer
            text = f"The {agent} chased the {patient}. Who did the {agent} chase?\nThe {patient}."
        norm = " ".join(text.casefold().split())
        if norm in seen:  # dedup by normalized text
            continue
        assert norm not in seen, f"duplicate exam text: {norm}"
        seen.add(norm)
        rows.append(_row(f"novel-{direction}-{len(rows):06d}", text, direction))
    if len(rows) != n:
        raise ValueError(f"only {len(rows)} unique rows available for n={n}")
    norms = [" ".join(r["text"].casefold().split()) for r in rows]
    assert len(set(norms)) == len(rows), "duplicate exam text in built rows"
    return rows


def score(model: Any, tok: Any, rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Thin wrapper on kicd_stage_qualified.exam with a 40-token generation cap."""
    from kicd_stage_qualified import exam

    raw = exam(model, tok, list(rows), max_new_tokens=40)
    return {**raw, "accuracy": raw["exact_accuracy"], "termination": raw["termination_rate"]}


def main() -> None:
    """Standalone regression baseline: score the accepted student on natural novel nouns."""
    from mentra.artifacts.language import load, restore_model, tokenizer_from_state
    from mentra.curriculum.planner import accepted

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n", type=int, default=DEFAULT_N)
    ap.add_argument("--seed", type=int, default=EXAM_SEED)
    ap.add_argument("--ledger", type=Path, default=LEDGER)
    args = ap.parse_args()

    assert_disjoint(NOVEL_NOUNS)
    parent = accepted(args.ledger)
    state = load(parent["checkpoint"])
    model, tok = restore_model(state), tokenizer_from_state(state)
    rows = build_role_exam(CORE_NOVEL_NOUNS, DEFAULT_PATIENTS, n=args.n, seed=args.seed)
    result = score(model, tok, rows)
    print(f"lesson={parent.get('lesson_id')} checkpoint={parent['checkpoint']}")
    print("Documentation baseline: accepted student is expected near 0.00 accuracy; "
          "a future curriculum should lift this without a gate.")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
