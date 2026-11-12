"""Unit gate: artifact atomic writes, hash and fail-closed checkpoint schema."""
import torch
import pytest
from mentra.artifacts.checkpoints import atomic_torch_save, file_sha256, load_checkpoint


def test_atomic_save_has_hash_but_rejects_unknown_schema(tmp_path):
    path = tmp_path / "test.pt"
    sha = atomic_torch_save({"marker": torch.ones(2)}, path)
    assert sha == file_sha256(path)
    assert len(sha) == 64
    with pytest.raises(ValueError, match="unsupported"):
        load_checkpoint(path)
