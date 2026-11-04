"""M0: deterministic, bounded syntax split helper (no accuracy claims)."""

import pytest

from mentra.syntax_splits import (
    SKILLS,
    STRUCTURE_FAMILIES,
    TRAINER_MAX_ENCODED_BYTES,
    make_syntax_splits,
    SyntaxExample,
)
from mentra.tokenizer import ByteTokenizer


def test_train_and_validation_structure_families_are_disjoint():
    splits = make_syntax_splits(train_terms=20, validation_terms=8)
    train_families = {e.structure_family for rows in splits["train"].values() for e in rows}
    val_families = {e.structure_family for rows in splits["val"].values() for e in rows}
    assert train_families
    assert val_families
    assert train_families.isdisjoint(val_families)


def test_actor_and_action_tokens_are_exact_disjoint_across_splits():
    splits = make_syntax_splits(train_terms=30, validation_terms=12)
    train_actors = {e.actor for rows in splits["train"].values() for e in rows}
    val_actors = {e.actor for rows in splits["val"].values() for e in rows}
    train_actions = {e.action for rows in splits["train"].values() for e in rows}
    val_actions = {e.action for rows in splits["val"].values() for e in rows}
    assert train_actors.isdisjoint(val_actors)
    assert train_actions.isdisjoint(val_actions)
    assert train_actors.isdisjoint(train_actions)
    assert val_actors.isdisjoint(val_actions)
    assert train_actors.isdisjoint(val_actions)
    assert train_actions.isdisjoint(val_actors)


def test_splits_are_reproducible_and_seed_sensitive():
    a = make_syntax_splits(seed=123, train_terms=10, validation_terms=5)
    b = make_syntax_splits(seed=123, train_terms=10, validation_terms=5)
    c = make_syntax_splits(seed=124, train_terms=10, validation_terms=5)
    assert a == b
    assert a != c


def test_examples_fit_trainer_65_byte_hard_cap():
    tokenizer = ByteTokenizer()
    splits = make_syntax_splits(train_terms=15, validation_terms=6)
    for split in splits.values():
        for skill, rows in split.items():
            assert skill in SKILLS
            assert rows
            for row in rows:
                assert isinstance(row, SyntaxExample)
                assert isinstance(row.prompt, str) and isinstance(row.answer, str)
                encoded = len(tokenizer.encode(row.prompt + row.answer + "\n"))
                assert encoded <= TRAINER_MAX_ENCODED_BYTES
                assert row.skill == skill


def test_boundary_65_bytes_accepted_and_66_bytes_rejected():
    # The helper's default contract is the trainer's 65-byte cap.
    assert TRAINER_MAX_ENCODED_BYTES == 65
    with pytest.raises(ValueError):
        make_syntax_splits(max_encoded_bytes=66)
    with pytest.raises(ValueError):
        make_syntax_splits(max_encoded_bytes=0)
    # A 65-byte request itself is accepted (default).
    splits = make_syntax_splits(max_encoded_bytes=65, train_terms=8, validation_terms=4)
    assert splits["train"] and splits["val"]


def test_small_context_can_still_reject_examples():
    with pytest.raises(ValueError):
        make_syntax_splits(
            train_terms=20,
            validation_terms=8,
            train_examples_per_family=20,
            validation_examples_per_family=10,
            context_size=3,
        )


def test_invalid_counts_are_rejected():
    with pytest.raises(ValueError):
        make_syntax_splits(train_terms=0)
    with pytest.raises(ValueError):
        make_syntax_splits(validation_terms=-1)
    with pytest.raises(ValueError):
        make_syntax_splits(train_examples_per_family=0)
    with pytest.raises(ValueError):
        make_syntax_splits(validation_examples_per_family=-2)


def test_invalid_family_configuration_is_rejected():
    with pytest.raises(ValueError):
        make_syntax_splits(train_families=("active",), validation_families=("active",))
    with pytest.raises(ValueError):
        make_syntax_splits(train_families=("not-a-family",))
    with pytest.raises(ValueError):
        make_syntax_splits(train_families="active")
    with pytest.raises(ValueError):
        make_syntax_splits(train_families=())


def test_reserved_final_seed_and_families_are_validated_not_generated():
    with pytest.raises(ValueError):
        make_syntax_splits(reserved_final_seed=707, seed=707)
    with pytest.raises(ValueError):
        make_syntax_splits(
            reserved_final_seed=999,
            reserved_final_families=("active",),
        )
    splits = make_syntax_splits(
        reserved_final_seed=999,
        reserved_final_families=("colon", "compact"),
    )
    assert set(splits) == {"train", "val"}


def test_excluded_lexemes_are_absent_without_false_secrecy():
    # Without coordination, an old V0.5/V0.6-like lexeme could otherwise be
    # generated.  Explicit exclusion is the supported control.
    baseline = make_syntax_splits(seed=500, train_terms=10, validation_terms=4)
    some_actor = sorted(
        {e.actor for rows in baseline["train"].values() for e in rows}
    )[0]
    filtered = make_syntax_splits(
        seed=500,
        train_terms=10,
        validation_terms=4,
        excluded_lexemes=(some_actor,),
    )
    all_lexemes = (
        {e.actor for rows in filtered["train"].values() for e in rows}
        | {e.action for rows in filtered["train"].values() for e in rows}
        | {e.actor for rows in filtered["val"].values() for e in rows}
        | {e.action for rows in filtered["val"].values() for e in rows}
    )
    assert some_actor not in all_lexemes


def test_cross_family_counts_and_no_collision():
    train_families = ("active", "colon")
    validation_families = ("reversed", "arrow")
    train_examples = 7
    validation_examples = 5
    splits = make_syntax_splits(
        train_families=train_families,
        validation_families=validation_families,
        train_examples_per_family=train_examples,
        validation_examples_per_family=validation_examples,
        train_terms=25,
        validation_terms=10,
    )
    for split_name, families, per_family in (
        ("train", train_families, train_examples),
        ("val", validation_families, validation_examples),
    ):
        rows = splits[split_name]
        assert set(rows) == {"who", "action"}
        assert len(rows["who"]) == len(families) * per_family
        assert len(rows["action"]) == len(families) * per_family
        # Each declared family appears exactly per_family times per skill.
        for family in families:
            for skill in SKILLS:
                assert sum(
                    e.structure_family == family for e in rows[skill]
                ) == per_family
    # Cross-family example keys do not collide within the same split.
    for split_name in ("train", "val"):
        keys = {
            (e.structure_family, e.actor, e.action, e.skill)
            for rows in splits[split_name].values()
            for e in rows
        }
        assert len(keys) == sum(
            len(rows) for rows in splits[split_name].values()
        )


def test_every_structure_family_is_known():
    assert set(STRUCTURE_FAMILIES)
    assert "active" in STRUCTURE_FAMILIES
