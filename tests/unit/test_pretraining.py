"""V5 importer contract: split boundaries, record receipts and no auxiliary leakage."""
import json
import zipfile
from pathlib import Path

import pytest

from mentra.data.pretraining import V5_ROOT, load_english_v5_archive


def _synthetic_archive(path: Path) -> Path:
    files = {}
    splits = {"train": 202, "validation": 26, "test": 20}
    for source_name, count in splits.items():
        rows = []
        for index in range(count):
            identity = f"{source_name}-{index:04d}"
            rows.append({
                "id": identity,
                "text": f"A unique V5 test paragraph {identity} describes a simple event and its result.",
                "metadata": {"language": "en", "split": source_name, "origin": "original_synthetic"},
            })
        member = f"{V5_ROOT}/{source_name}.jsonl"
        files[member] = "".join(json.dumps(row) + "\n" for row in rows).encode()
    manifest = {
        "version": "5.0", "language": "en",
        "main_language_corpus": {"documents": 248},
    }
    files[f"{V5_ROOT}/manifest.json"] = json.dumps(manifest).encode()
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
