"""V5 importer contract: split boundaries, record receipts and no auxiliary leakage."""
import json
import zipfile
from pathlib import Path

import pytest

from mentra.data.pretraining import (
    V5_ROOT, V6_ROOT, holdout_curriculum_development, load_english_archive,
    load_english_v5_archive, load_english_v6_archive,
)


def _synthetic_archive(path: Path, *, root: str = V5_ROOT, version: str = "5.0",
                       splits: dict[str, int] | None = None, curriculum: bool = False) -> Path:
    splits = splits or {"train": 202, "validation": 26, "test": 20}
    files = {}
    for source_name, count in splits.items():
        rows = []
        for index in range(count):
            identity = f"{source_name}-{index:04d}"
            language = "sw" if version == "6.0" and source_name == "train" and index == 0 else "en"
            metadata = {"language": language, "split": source_name, "origin": "original_synthetic"}
            if curriculum and source_name == "train":
                metadata["source_path"] = f"cleaned/unit/lesson-{index // 10:03d}.txt"
            rows.append({
                "id": identity,
                "text": f"A unique V{version[0]} test paragraph {identity} describes a simple event and its result.",
                "metadata": metadata,
            })
        member = f"{root}/{source_name}.jsonl"
        files[member] = "".join(json.dumps(row) + "\n" for row in rows).encode()
    manifest = {
        "version": version, "language": "en",
        "main_language_corpus": {"documents": sum(splits.values())},
    }
    files[f"{root}/manifest.json"] = json.dumps(manifest).encode()
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for member, raw in files.items():
            archive.writestr(member, raw)
    return path


def test_v5_main_stream_splits_and_provenance(tmp_path):
    records = load_english_v5_archive(
        _synthetic_archive(tmp_path / "v5.zip"), verify_sha256=False
    )
    assert len(records) == 248
    assert {split: sum(row["split"] == split for row in records)
            for split in ("train", "development", "sealed")} == {
                "train": 202, "development": 26, "sealed": 20}
    assert all(row["stage"] == "paragraphs" for row in records)
    assert all(row["license"] == "owner-authorized" and row["approved"] for row in records)
    assert all(row["consent"] and row["sha256"] for row in records)


def test_auxiliary_reasoning_is_not_imported(tmp_path):
    records = load_english_v5_archive(
        _synthetic_archive(tmp_path / "v5.zip"), verify_sha256=False
    )
    assert len(records) == 248
    assert all(row["id"].startswith("english-v5:") for row in records)


def test_wrong_archive_hash_is_rejected(tmp_path):
    path = tmp_path / "wrong.zip"
    path.write_bytes(b"not the V5 archive")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_english_v5_archive(path)


def test_v6_main_stream_keeps_appended_documents_and_languages(tmp_path):
    records = load_english_v6_archive(
        _synthetic_archive(
            tmp_path / "v6.zip", root=V6_ROOT, version="6.0",
            splits={"train": 2704, "validation": 26, "test": 20},
        ),
        verify_sha256=False,
    )
    assert len(records) == 2750
    assert {split: sum(row["split"] == split for row in records)
            for split in ("train", "development", "sealed")} == {
                "train": 2704, "development": 26, "sealed": 20}
    assert all(row["id"].startswith("english-v6:") for row in records)
    assert all(row["version"] == "6.0" for row in records)
    assert {row["language"] for row in records} == {"en", "sw"}


def test_archive_loader_detects_manifest_version(tmp_path):
    records = load_english_archive(
        _synthetic_archive(
            tmp_path / "v6.zip", root=V6_ROOT, version="6.0",
            splits={"train": 2704, "validation": 26, "test": 20},
        ),
        verify_sha256=False,
    )
    assert records[0]["version"] == "6.0"


def test_unsupported_manifest_version_is_rejected(tmp_path):
    path = _synthetic_archive(tmp_path / "v7.zip", version="7.0")
    with pytest.raises(ValueError, match="unsupported English pretraining corpus version"):
        load_english_archive(path, verify_sha256=False)


def test_archive_loader_detects_v5_version(tmp_path):
    records = load_english_archive(_synthetic_archive(tmp_path / "v5.zip"), verify_sha256=False)
    assert records[0]["version"] == "5.0"
    assert all(row["id"].startswith("english-v5:") for row in records)


def test_unrecognized_archive_hash_is_rejected_before_manifest_parse(tmp_path):
    path = tmp_path / "tampered.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(f"{V5_ROOT}/manifest.json", b"not json")
    with pytest.raises(ValueError, match="unrecognized English pretraining archive SHA-256"):
        load_english_archive(path)


def test_non_string_manifest_version_is_rejected(tmp_path):
    path = _synthetic_archive(tmp_path / "v6.zip", root=V6_ROOT, version=["6.0"])
    with pytest.raises(ValueError, match="unsupported English pretraining corpus version"):
        load_english_archive(path, verify_sha256=False)


def test_curriculum_holdout_is_source_disjoint_and_deterministic(tmp_path):
    records = load_english_v6_archive(
        _synthetic_archive(
            tmp_path / "v6.zip", root=V6_ROOT, version="6.0",
            splits={"train": 2704, "validation": 26, "test": 20}, curriculum=True,
        ),
        verify_sha256=False,
    )
    held = holdout_curriculum_development(records, fraction=0.1)
    again = holdout_curriculum_development(records, fraction=0.1)
    assert [(row["id"], row["split"]) for row in held] == [(row["id"], row["split"]) for row in again]
    counts = {name: sum(row["split"] == name for row in held)
              for name in ("train", "development", "sealed")}
    moved = counts["development"] - 26
    assert counts["sealed"] == 20
    assert counts["train"] == 2704 - moved
    assert 271 <= moved <= 281
    groups: dict[str, set[str]] = {}
    for row in held:
        source = row["metadata"].get("source_path")
        if source:
            groups.setdefault(source, set()).add(row["split"])
    assert groups and all(len(splits) == 1 for splits in groups.values())


def test_curriculum_holdout_rejects_invalid_fraction():
    with pytest.raises(ValueError, match="fraction"):
        holdout_curriculum_development([], fraction=1.0)



def test_foundation_checkpoint_uses_stable_tensor_digest(tmp_path):
    import torch
    from mentra.artifacts.language import (
        SCHEMA, restore_model, stable_weights_digest, tokenizer_from_state,
    )
    from mentra.modeling.language import LanguageConfig, LanguageModel

    from mentra.tokenization.bpe import ByteBPE

    # Exercise the same content hash before and after state-dict serialization.
    model = LanguageModel(LanguageConfig.foundation())
    state_dict = {name: tensor.detach().clone() for name, tensor in model.state_dict().items()}
    expected = stable_weights_digest(state_dict)
    torch.save(state_dict, tmp_path / "weights.pt")
    recovered = torch.load(tmp_path / "weights.pt", map_location="cpu", weights_only=True)
    assert stable_weights_digest(recovered) == expected

def test_foundation_validation_control_reduces_lr_then_stops():
    from mentra.training.language import LanguageOptions, _advance_validation_control

    options = LanguageOptions(
        profile="foundation",
        total_steps=10000,
        sequence_length=128,
        device="cpu",
        early_stopping_patience=3,
        early_stopping_min_delta=0.01,
        lr_plateau_patience=2,
        lr_plateau_factor=0.5,
        min_learning_rate=1e-5,
    )
    state = {
        "best_development_loss": float("inf"),
        "patience_best_loss": float("inf"),
        "best_step": 0,
        "bad_evaluations": 0,
        "lr_bad_evaluations": 0,
        "current_learning_rate": options.learning_rate,
        "lr_reductions": 0,
    }

    state, is_best, should_stop = _advance_validation_control(state, 1.0, 50, options)
    assert is_best and not should_stop

    state, is_best, should_stop = _advance_validation_control(state, 0.995, 100, options)
    assert is_best and not should_stop
    assert state["bad_evaluations"] == 1

    state, is_best, should_stop = _advance_validation_control(state, 0.994, 150, options)
    assert is_best and not should_stop
    assert state["current_learning_rate"] == options.learning_rate * 0.5
    assert state["lr_reductions"] == 1

    state, is_best, should_stop = _advance_validation_control(state, 1.001, 200, options)
    assert not is_best and should_stop
    assert state["best_step"] == 150
    assert state["best_development_loss"] == 0.994

def test_resolve_best_uses_verified_best_pointer(tmp_path, monkeypatch):
    import mentra.artifacts.language as artifacts

    output = tmp_path / "run"
    output.mkdir()
    checkpoint = output / "step-00000007.pt"
    checkpoint.write_bytes(b"test checkpoint placeholder")
    weights_sha = "a" * 64
    (output / "best.json").write_text(json.dumps({
        "checkpoint": checkpoint.name,
        "sha256": "b" * 64,
        "step": 7,
        "development_loss": 0.42,
        "weights_sha256": weights_sha,
    }), encoding="utf-8")
    monkeypatch.setattr(
        artifacts, "load",
        lambda path, expected_sha256: {"step": 7, "weights_sha256": weights_sha},
    )

    assert artifacts.resolve_best(output) == checkpoint

