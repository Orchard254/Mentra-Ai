from pathlib import Path

import torch

from mentra.data.reasoning import PHASES, encode_trajectory
from mentra.tokenization.bpe import ByteBPE
from mentra.training.reasoning import ReasoningOptions, train_reasoning


FIXTURE_TOKENIZER = Path(__file__).resolve().parents[1] / "fixtures" / "mentra-frozen-tokenizer.json"


def _record(record_id, source_document, split="train"):
    return {
        "record_id": record_id,
        "source_document": source_document,
        "question": "What is the shared category?",
        "phases": {key: f"Phase {index + 1} identifies the relevant relationship."
                   for index, (key, _) in enumerate(PHASES)},
    }


def test_frozen_bpe_offsets_match_standard_encoding_and_cover_bytes():
    tokenizer = ByteBPE.load(FIXTURE_TOKENIZER)
    text = "Question:\nWhat is Mentra?\n\nIntent Recognition:\nIdentify the task.\n"
    ids, offsets = tokenizer.encode_with_offsets(text, boundaries=True)
    assert ids == tokenizer.encode(text, boundaries=True)
    assert len(ids) == len(offsets)
    raw = text.encode("utf-8")
    for token, (start, end) in zip(ids[1:-1], offsets[1:-1]):
        assert tokenizer.vocabulary[token] == raw[start:end]
    assert offsets[0] == (0, 0)
    assert offsets[-1] == (len(raw), len(raw))



def test_optimized_bpe_matches_original_ranked_merge_semantics():
    tokenizer = ByteBPE.load(FIXTURE_TOKENIZER)
    samples = ["aaaaaaa", "abababab", "Mentra — Nairobi 🧠", "the quick brown fox " * 4]
    for text in samples:
        ids = [value + 4 for value in text.encode("utf-8")]
        for replacement, pair in enumerate(tokenizer.merges, start=260):
            merged = []
            index = 0
            while index < len(ids):
                if index + 1 < len(ids) and (ids[index], ids[index + 1]) == pair:
                    merged.append(replacement)
                    index += 2
                else:
                    merged.append(ids[index])
                    index += 1
            ids = merged
        expected = [1, *ids, 2]
        assert tokenizer.encode(text, boundaries=True) == expected


def test_complete_trajectory_supervises_all_six_phases_and_eos():
    tokenizer = ByteBPE.load(FIXTURE_TOKENIZER)
    record = _record("SMOKE-001", "smoke-train-a")
    example = encode_trajectory(record, tokenizer, context_size=8192)
    assert len(example.input_ids) == len(example.target_ids) == len(example.phase_ids)
    assert len(example.input_ids) == example.token_count
    assert set(example.phase_ids) == {-1, 0, 1, 2, 3, 4, 5}
    assert example.phase_ids[-1] == 5
    assert all(any(value == phase for value in example.phase_ids) for phase in range(6))
    assert tokenizer.decode(list(example.input_ids[1:]) + [example.target_ids[-1]]).endswith(
        "Phase 6 identifies the relevant relationship.\n"
    )


def test_reasoning_smoke_training_replays_whole_trajectories_and_saves_candidate(tmp_path):
    tokenizer = ByteBPE.load(FIXTURE_TOKENIZER)
    training = [
        _record("SMOKE-001", "train-source-a"),
        _record("SMOKE-002", "train-source-b"),
    ]
    development = [_record("SMOKE-003", "development-source-a", "development")]
    options = ReasoningOptions(
        profile="smoke",
        epochs=1,
        gradient_accumulation_steps=2,
        checkpoint_every_updates=1,
        early_stopping_patience=1,
        require_t4=False,
    )
    report = train_reasoning(
        training, development, tokenizer, tmp_path / "reasoning",
        options, manifest_sha256="a" * 64,
    )
    assert report["status"] == "candidate_only"
    assert report["heldout_test_used"] is False
    assert report["epochs_completed"] == 1
    assert Path(report["best_checkpoint"]).is_file()
    assert Path(report["latest_checkpoint"]).is_file()
    assert all(key in report["loss_history"][0]["train_phase_losses"] for key, _ in PHASES)
    assert set(report["loss_history"][0]["development"]["phase_losses"]) == {
        key for key, _ in PHASES
    }
    state = torch.load(report["best_checkpoint"], map_location="cpu", weights_only=False)
    assert state["schema"] == "mentra-reasoning-training-v1"
    assert state["config"]["profile"] == "smoke"
