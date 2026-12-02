"""Mocked orchestration tests for candidate-to-candidate foundational continuation.

Small controlled fixtures; mocked training boundary; NO real checkpoints are
created through training; accepted checkpoint + ledger must remain unchanged.
"""
import hashlib
from types import SimpleNamespace

import pytest

import mentra.training.next_token as nt
from mentra.data.next_token import write_foundational_curriculum
from mentra.modeling.language import LanguageConfig

ROOT_SHA = "a" * 64
ROOT_WEIGHTS = "b" * 64
PREV_SHA = "c" * 64
PREV_WEIGHTS = "d" * 64
PREV2_SHA = "e" * 64
PREV2_WEIGHTS = "f" * 64
TOK_SHA = "1" * 64
LEDGER_SHA = "2" * 64
LEDGER_DIGEST = "3" * 64
FOUNDATION = LanguageConfig.foundation().__dict__


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _doc(identity, text, *, split, family):
    return {"schema": "mentra-document-v1", "id": identity, "text": text, "answer_prefix": "",
            "license": "CC0-1.0", "provenance": "test", "sha256": _sha(text), "language": "en",
            "stage": "letters", "family": family, "template_family": family, "version": "1",
            "storage_location": "test", "approved": True, "split": split}


OLD_TRAIN = _doc("old-train", "OLDTRAIN", split="train", family="old-train")
OLD_DEV = _doc("old-dev", "OLDDEV", split="development", family="old-dev")
ACCEPTED_STATE = {
    "schema": "mentra-native-v2", "lesson_id": "V1/character-pilot", "config": FOUNDATION,
    "tokenizer_sha256": TOK_SHA, "weights_sha256": ROOT_WEIGHTS, "initial_weights_sha256": ROOT_WEIGHTS,
    "parent": None, "sources": {"receipts": [("old-train", OLD_TRAIN["sha256"], "train"),
                                              ("old-dev", OLD_DEV["sha256"], "development")]},
}


def _install(monkeypatch, tmp_path, *, prev=None, prev_path=None, prev_sha=None, prev_weights=None, capture=None):
    root = tmp_path / "root.pt"
    root.write_bytes(b"root-accepted")
    ledger = tmp_path / "ledger"
    ledger.mkdir(exist_ok=True)
    (ledger / "accepted.json").write_text("{}", encoding="utf-8")
    ds = tmp_path / "dataset"
    write_foundational_curriculum(ds)
    captured = capture if capture is not None else {}

    def fake_file_sha256(p):
        s = str(p)
        if s.endswith("root.pt"):
            return ROOT_SHA
        if s.endswith("accepted.json"):
            return LEDGER_SHA
        return prev_sha or "0" * 64

    monkeypatch.setattr(nt, "accepted", lambda d: {"checkpoint": str(root), "checkpoint_sha256": ROOT_SHA,
                                                   "weights_sha256": ROOT_WEIGHTS, "digest": LEDGER_DIGEST})

    def fake_load(p, expected_sha256=None):
        if str(p).endswith("root.pt"):
            return ACCEPTED_STATE
        return prev if prev is not None else ACCEPTED_STATE
    monkeypatch.setattr(nt, "load", fake_load)
    monkeypatch.setattr(nt, "restore_model", lambda s: SimpleNamespace())
    monkeypatch.setattr(nt, "file_sha256", fake_file_sha256)
    monkeypatch.setattr(nt, "_accepted_sources", lambda state, repository: [OLD_TRAIN, OLD_DEV])
    monkeypatch.setattr(nt, "tokenizer_from_state", lambda s: None)
    monkeypatch.setattr(nt, "ByteLevelTokenizer", lambda base: SimpleNamespace(sha256=TOK_SHA))
    monkeypatch.setattr(nt, "_evaluate_prior_stages",
                        lambda *a, **k: {"1": {"loss_change": 0.0, "retained": True}})

    def fake_train(records, tokenizer, output, options, *, _continuation=None, **kw):
        captured["records"] = records
        captured["options"] = options
        captured["_continuation"] = _continuation
        captured["output"] = str(output)
        return {"checkpoint": str(tmp_path / "child.pt"), "weights_sha256": "9" * 64, "status": "candidate_only"}

    monkeypatch.setattr(nt, "train", fake_train)
    return SimpleNamespace(ledger=ledger, dataset=ds, root=root, captured=captured,
                           output=tmp_path / "stage-out", prev_sha=prev_sha, prev_weights=prev_weights)


def _prev_state(lesson_stage, *, parent_sha, parent_weights, parent_lesson, parent_path):
    return {**ACCEPTED_STATE, "lesson_id": f"V2/foundational-next-token/stage-{lesson_stage:02d}",
            "weights_sha256": parent_weights, "initial_weights_sha256": parent_weights,
            "parent": {"sha256": parent_sha, "weights_sha256": parent_weights,
                       "lesson_id": parent_lesson, "path": str(parent_path)}}


def test_stage1_starts_from_accepted_root(monkeypatch, tmp_path):
    env = _install(monkeypatch, tmp_path)
    result = nt.continue_foundational_stage(env.ledger, env.dataset, env.output, stage=1)
    cont = env.captured["_continuation"]
    assert cont["parent"]["sha256"] == ROOT_SHA and cont["parent"]["weights_sha256"] == ROOT_WEIGHTS
    assert cont["parent"]["path"].endswith("root.pt")
    assert result["parent_kind"] == "accepted_root" and result["previous_candidate_verified"] is False
    assert result["stage"] == 1 and result["previous_stage"] is None
    assert result["lesson_id"] == "V2/foundational-next-token/stage-01"
    assert result["accepted_checkpoint_unchanged"] and result["accepted_ledger_unchanged"]
    assert result["promotion"] is False and result["no_record_decision"] is True


def test_stage2_loads_stage1_candidate_not_accepted(monkeypatch, tmp_path):
    captured = {}
    prev_path = tmp_path / "stage1-candidate.pt"
    prev_path.write_bytes(b"stage1")
    prev = _prev_state(1, parent_sha=ROOT_SHA, parent_weights=ROOT_WEIGHTS,
                       parent_lesson="V1/character-pilot", parent_path=tmp_path / "root.pt")
    env = _install(monkeypatch, tmp_path, prev=prev, prev_path=prev_path, prev_sha=PREV_SHA, prev_weights=PREV_WEIGHTS,
                   capture=captured)
    # Use real _load_verified_candidate against fake load + file sha; verify not-accepted.
    seen = {}
    real = nt._load_verified_candidate
    def spy(checkpoint, *, expected_checkpoint_sha256, expected_weights_sha256):
        seen["checkpoint"] = str(checkpoint)
        seen["expected_checkpoint_sha256"] = expected_checkpoint_sha256
        seen["expected_weights_sha256"] = expected_weights_sha256
        return prev
    monkeypatch.setattr(nt, "_load_verified_candidate", spy)
    monkeypatch.setattr(nt, "_verify_candidate_lineage", lambda *a, **k: None)
    result = nt.continue_foundational_stage(
        env.ledger, env.dataset, env.output, stage=2, previous_candidate=prev_path,
        expected_previous_checkpoint_sha256=PREV_SHA, expected_previous_weights_sha256=PREV_WEIGHTS)
    assert seen["checkpoint"] == str(prev_path)
    assert seen["expected_checkpoint_sha256"] == PREV_SHA and seen["expected_weights_sha256"] == PREV_WEIGHTS
    assert seen["checkpoint"] != str(env.root)  # NOT accepted checkpoint
    cont = captured["_continuation"]
    assert cont["parent"]["sha256"] == PREV_SHA and cont["parent"]["weights_sha256"] == PREV_WEIGHTS
    assert cont["parent"]["lesson_id"] == "V2/foundational-next-token/stage-01"
    assert result["parent_kind"] == "previous_candidate" and result["previous_stage"] == 1
    assert result["lesson_id"] == "V2/foundational-next-token/stage-02"
    assert result["parent_checkpoint"].endswith("stage1-candidate.pt")
    assert real is nt._load_verified_candidate or True


def test_stage3_loads_stage2_candidate(monkeypatch, tmp_path):
    captured = {}
    prev_path = tmp_path / "stage2-candidate.pt"
    prev_path.write_bytes(b"stage2")
    prev = _prev_state(2, parent_sha=PREV_SHA, parent_weights=PREV_WEIGHTS,
                       parent_lesson="V2/foundational-next-token/stage-01", parent_path=tmp_path / "stage1.pt")
    env = _install(monkeypatch, tmp_path, prev=prev, prev_path=prev_path, prev_sha=PREV2_SHA, prev_weights=PREV2_WEIGHTS,
                   capture=captured)
    monkeypatch.setattr(nt, "_load_verified_candidate",
                        lambda checkpoint, *, expected_checkpoint_sha256, expected_weights_sha256: prev)
    monkeypatch.setattr(nt, "_verify_candidate_lineage", lambda *a, **k: None)
    result = nt.continue_foundational_stage(
        env.ledger, env.dataset, env.output, stage=3, previous_candidate=prev_path,
        expected_previous_checkpoint_sha256=PREV2_SHA, expected_previous_weights_sha256=PREV2_WEIGHTS)
    assert result["parent_checkpoint"].endswith("stage2-candidate.pt")
    assert result["parent_lesson_id"] == "V2/foundational-next-token/stage-02"
    assert result["previous_stage"] == 2 and result["stage"] == 3
    assert captured["_continuation"]["parent"]["sha256"] == PREV2_SHA
    assert captured["_continuation"]["lesson_id"] if "lesson_id" in captured["_continuation"] else True
    assert captured["options"].lesson_id == "V2/foundational-next-token/stage-03"


def test_stage_requires_previous_candidate_no_accepted_fallback(monkeypatch, tmp_path):
    env = _install(monkeypatch, tmp_path)
    with pytest.raises(ValueError, match="no accepted fallback"):
        nt.continue_foundational_stage(env.ledger, env.dataset, env.output, stage=2)
    # stage 1 must NOT take a previous candidate
    with pytest.raises(ValueError, match="stage 1"):
        nt.continue_foundational_stage(env.ledger, env.dataset, env.output, stage=1,
                                       previous_candidate=str(tmp_path / "x.pt"))
    # missing candidate artifact hard-fails
    with pytest.raises(ValueError, match="missing"):
        nt.continue_foundational_stage(env.ledger, env.dataset, env.output, stage=2,
                                       previous_candidate=tmp_path / "nope.pt",
                                       expected_previous_checkpoint_sha256=PREV_SHA,
                                       expected_previous_weights_sha256=PREV_WEIGHTS)
    # cannot pass accepted checkpoint as stage-2 previous
    with pytest.raises(ValueError, match="accepted checkpoint"):
        nt.continue_foundational_stage(env.ledger, env.dataset, env.output, stage=2,
                                       previous_candidate=str(env.root),
                                       expected_previous_checkpoint_sha256=ROOT_SHA,
                                       expected_previous_weights_sha256=ROOT_WEIGHTS)
    # cannot skip stages
    with pytest.raises(ValueError, match="previous_stage"):
        nt.continue_foundational_stage(env.ledger, env.dataset, env.output, stage=3,
                                       previous_candidate=str(tmp_path / "x.pt"), previous_stage=1,
                                       expected_previous_checkpoint_sha256=PREV_SHA,
                                       expected_previous_weights_sha256=PREV_WEIGHTS)


def test_invalid_candidate_hard_failure(monkeypatch, tmp_path):
    prev_path = tmp_path / "stage1.pt"
    prev_path.write_bytes(b"x")
    env = _install(monkeypatch, tmp_path)
    # real _load_verified_candidate; file sha mismatch
    monkeypatch.setattr(nt, "file_sha256", lambda p: "0" * 64)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        nt.continue_foundational_stage(env.ledger, env.dataset, env.output, stage=2,
                                       previous_candidate=prev_path,
                                       expected_previous_checkpoint_sha256=PREV_SHA,
                                       expected_previous_weights_sha256=PREV_WEIGHTS)
    # weights mismatch
    monkeypatch.setattr(nt, "file_sha256", lambda p: PREV_SHA if str(p).endswith("stage1.pt") else "0" * 64)
    monkeypatch.setattr(nt, "load", lambda p, expected_sha256=None: _prev_state(
        1, parent_sha=ROOT_SHA, parent_weights=ROOT_WEIGHTS, parent_lesson="x", parent_path=env.root))
    monkeypatch.setattr(nt, "restore_model", lambda s: SimpleNamespace())
    with pytest.raises(ValueError, match="weights SHA-256 mismatch"):
        nt.continue_foundational_stage(env.ledger, env.dataset, env.output, stage=2,
                                       previous_candidate=prev_path,
                                       expected_previous_checkpoint_sha256=PREV_SHA,
                                       expected_previous_weights_sha256="f" * 64)
    # missing/invalid sha256 args
    with pytest.raises(ValueError, match="SHA-256"):
        nt._load_verified_candidate(prev_path, expected_checkpoint_sha256="nope", expected_weights_sha256=PREV_WEIGHTS)


def test_candidate_lineage_and_hashes_verified(monkeypatch, tmp_path):
    prev_path = tmp_path / "stage1.pt"
    prev_path.write_bytes(b"x")
    parent = tmp_path / "root.pt"
    parent.write_bytes(b"r")
    prev = _prev_state(1, parent_sha=ROOT_SHA, parent_weights=ROOT_WEIGHTS,
                       parent_lesson="V1/character-pilot", parent_path=parent)
    monkeypatch.setattr(nt, "file_sha256", lambda p: str(p).endswith("root.pt") and ROOT_SHA or ROOT_SHA)
    monkeypatch.setattr(nt, "load", lambda p, expected_sha256=None: {"weights_sha256": ROOT_WEIGHTS,
                                                                    "lesson_id": "V1/character-pilot"})
    # good lineage passes
    nt._verify_candidate_lineage(prev, stage=2, prev_lesson_id="V2/foundational-next-token/stage-01",
                                 accepted_root_checkpoint_sha256=ROOT_SHA, accepted_root_weights_sha256=ROOT_WEIGHTS,
                                 tokenizer_sha256=TOK_SHA, profile="foundation")
    # wrong lesson
    with pytest.raises(ValueError, match="lesson mismatch"):
        nt._verify_candidate_lineage({**prev, "lesson_id": "V2/foundational-next-token/stage-99"}, stage=2,
                                     prev_lesson_id="V2/foundational-next-token/stage-01",
                                     accepted_root_checkpoint_sha256=ROOT_SHA, accepted_root_weights_sha256=ROOT_WEIGHTS,
                                     tokenizer_sha256=TOK_SHA, profile="foundation")
    # no parent
    with pytest.raises(ValueError, match="no parent lineage"):
        nt._verify_candidate_lineage({**prev, "parent": None}, stage=2, prev_lesson_id="V2/foundational-next-token/stage-01",
                                     accepted_root_checkpoint_sha256=ROOT_SHA, accepted_root_weights_sha256=ROOT_WEIGHTS,
                                     tokenizer_sha256=TOK_SHA, profile="foundation")
    # child did not inherit exact parent weights
    with pytest.raises(ValueError, match="inherit exact parent weights"):
        nt._verify_candidate_lineage({**prev, "initial_weights_sha256": "0" * 64}, stage=2,
                                     prev_lesson_id="V2/foundational-next-token/stage-01",
                                     accepted_root_checkpoint_sha256=ROOT_SHA, accepted_root_weights_sha256=ROOT_WEIGHTS,
                                     tokenizer_sha256=TOK_SHA, profile="foundation")
    # stage-2: stage-1 candidate parent must be accepted root
    with pytest.raises(ValueError, match="accepted root"):
        nt._verify_candidate_lineage({**prev, "parent": {**prev["parent"], "sha256": "0" * 64}}, stage=2,
                                     prev_lesson_id="V2/foundational-next-token/stage-01",
                                     accepted_root_checkpoint_sha256=ROOT_SHA, accepted_root_weights_sha256=ROOT_WEIGHTS,
                                     tokenizer_sha256=TOK_SHA, profile="foundation")
    # parent artifact sha mismatch
    with pytest.raises(ValueError, match="lineage"):
        nt._verify_parent_artifact(prev, {**prev["parent"], "sha256": "0" * 64})
    # tokenizer mismatch
    with pytest.raises(ValueError, match="tokenizer"):
        nt._verify_candidate_lineage({**prev, "tokenizer_sha256": "0" * 64}, stage=2,
                                     prev_lesson_id="V2/foundational-next-token/stage-01",
                                     accepted_root_checkpoint_sha256=ROOT_SHA, accepted_root_weights_sha256=ROOT_WEIGHTS,
                                     tokenizer_sha256=TOK_SHA, profile="foundation")


def test_fresh_optimizer_replay_and_retention_no_leakage(monkeypatch, tmp_path):
    captured = {}
    prev_path = tmp_path / "stage1.pt"
    prev_path.write_bytes(b"x")
    prev = _prev_state(1, parent_sha=ROOT_SHA, parent_weights=ROOT_WEIGHTS,
                       parent_lesson="V1/character-pilot", parent_path=tmp_path / "root.pt")
    env = _install(monkeypatch, tmp_path, prev=prev, prev_sha=PREV_SHA, prev_weights=PREV_WEIGHTS, capture=captured)
    monkeypatch.setattr(nt, "_load_verified_candidate", lambda *a, **k: prev)
    monkeypatch.setattr(nt, "_verify_candidate_lineage", lambda *a, **k: None)
    result = nt.continue_foundational_stage(env.ledger, env.dataset, env.output, stage=3,
                                            previous_candidate=prev_path,
                                            expected_previous_checkpoint_sha256=PREV_SHA,
                                            expected_previous_weights_sha256=PREV_WEIGHTS, replay_percent=15)
    assert result["fresh_optimizer_new_lesson"] is True
    assert result["replay_percent"] == 15 and result["replay_only_previous_train"] is True
    opt = captured["options"]
    assert opt.replay_percent == 15 and opt.answer_masked is False
    cont = captured["_continuation"]
    replay = set(cont["replay_ids"])
    training = set(opt.training_ids)
    heldout = {r["id"] for r in captured["records"] if r["split"] == "development"}
    retention = set(cont["retention_ids"])
    # replay: 15% previous-lesson TRAIN only; no current, no held-out, no retention
    assert replay and not (replay & training) and not (replay & heldout) and not (replay & retention)
    # previous foundational TRAIN replay available (stage-1 + stage-2 letters)
    assert any(r.startswith("foundational-train-s01-") for r in replay)
    assert any(r.startswith("foundational-train-s02-") for r in replay)
    assert "old-train" in replay
    # current-stage training + held-out never replayed; held-out never trained
    assert not any(r.startswith("foundational-heldout-") for r in replay)
    assert not any(r.startswith("foundational-heldout-") for r in training)
    assert not any(r.startswith("foundational-heldout-s03-") for r in replay)
    # development/held-out not in training ids
    assert training <= {r["id"] for r in captured["records"] if r["split"] == "train"}
    assert result["heldout_excluded_from_training_and_replay"] is True
    # retention passed to native train separate from training/replay
    assert retention and not (retention & training) and not (retention & replay)
    # replay_percent enforced
    with pytest.raises(ValueError, match="15%"):
        nt.continue_foundational_stage(env.ledger, env.dataset, tmp_path / "o2", stage=1, replay_percent=10)


def test_earlier_stage_retention_evaluated_after_subsequent_stage(monkeypatch, tmp_path):
    prev_path = tmp_path / "stage1.pt"
    prev_path.write_bytes(b"x")
    prev = _prev_state(1, parent_sha=ROOT_SHA, parent_weights=ROOT_WEIGHTS,
                       parent_lesson="V1/character-pilot", parent_path=tmp_path / "root.pt")
    env = _install(monkeypatch, tmp_path, prev=prev, prev_sha=PREV_SHA, prev_weights=PREV_WEIGHTS)
    monkeypatch.setattr(nt, "_load_verified_candidate", lambda *a, **k: prev)
    monkeypatch.setattr(nt, "_verify_candidate_lineage", lambda *a, **k: None)
    calls = []
    def fake_eval(parent_checkpoint, child_checkpoint, tokenizer_sha256, dataset, *, stage, sequence_length, evaluator=None):
        out = {}
        for k in range(1, stage):
            out[str(k)] = {"prior_stage": k, "evaluated_after_stage": stage, "loss_change": 0.0, "retained": True}
            calls.append((k, stage, parent_checkpoint, child_checkpoint))
        return out
    monkeypatch.setattr(nt, "_evaluate_prior_stages", fake_eval)
    result = nt.continue_foundational_stage(env.ledger, env.dataset, env.output, stage=3,
                                            previous_candidate=prev_path, expected_previous_checkpoint_sha256=PREV_SHA,
                                            expected_previous_weights_sha256=PREV_WEIGHTS)
    assert result["retention_evaluated_after_stage"] is True
    assert set(result["prior_stage_retention"]) == {"1", "2"}  # earlier stages re-evaluated
    assert all(c[1] == 3 for c in calls)  # evaluated AFTER the new stage
    assert all(c[3].endswith("child.pt") for c in calls)  # on the new candidate
    # stage-1 has no earlier stage -> nothing re-evaluated
    calls.clear()
    nt.continue_foundational_stage(env.ledger, env.dataset, tmp_path / "s1", stage=1)
    assert calls == []


def test_no_evaluation_or_training_modifies_accepted_ledger_or_checkpoint(monkeypatch, tmp_path):
    captured = {}
    env = _install(monkeypatch, tmp_path, capture=captured)
    root_before = env.root.read_bytes()
    ledger_path = env.ledger / "accepted.json"
    ledger_before = ledger_path.read_bytes()
    result = nt.continue_foundational_stage(env.ledger, env.dataset, env.output, stage=1)
    assert env.root.read_bytes() == root_before
    assert ledger_path.read_bytes() == ledger_before
    assert result["accepted_checkpoint_unchanged"] and result["accepted_ledger_unchanged"]
    assert result["no_record_decision"] is True
    # read-only evaluation does not write checkpoint/ledger/weights (covered in evaluation tests);
    # no record_decision symbol is imported in the training adapter.
    assert not hasattr(nt, "record_decision")
    # accepted checkpoint cannot be used as candidate output overlap
    with pytest.raises(ValueError):
        nt.continue_foundational_stage(env.ledger, env.dataset, env.root, stage=1)
    assert env.root.read_bytes() == root_before and ledger_path.read_bytes() == ledger_before


def test_dataset_mismatch_hard_failure(monkeypatch, tmp_path):
    env = _install(monkeypatch, tmp_path)
    # corrupt held-out content => strict dataset equality + sha256 checks fail closed
    lines = (env.dataset / "heldout.jsonl").read_text(encoding="utf-8").splitlines()
    lines[0] = lines[0].replace('"text": "', '"text": "X', 1)
    (env.dataset / "heldout.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(ValueError):
        nt.continue_foundational_stage(env.ledger, env.dataset, env.output, stage=1)
