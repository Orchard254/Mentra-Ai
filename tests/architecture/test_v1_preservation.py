"""V2 must not rewrite the accepted V1 student or historical evidence."""
import hashlib
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
PIN = ROOT / "architecture/v1-preservation.json"
MANIFEST_PATH = "research/f1-acceptance/acceptance-manifest.json"


def preservation_errors(root: Path, files: dict[str, str]) -> list[str]:
    """Hash only; never interpret historical exam content or load checkpoint bytes."""
    errors = []
    for name, expected in files.items():
        path = root / name
        if not path.is_file():
            errors.append(f"missing:{name}")
        elif hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != expected:
            errors.append(f"changed:{name}")
    return errors


def test_v1_sources_and_research_remain_at_pinned_baseline():
    pin = json.loads(PIN.read_text(encoding="utf-8"))
    assert pin["schema"] == "mentra.v1-preservation.v1"
    assert pin["baseline_commit"] == "110893690e48039045f138b5e3cf448e0dbc3f33"
    assert MANIFEST_PATH in pin["files"]
    for path in ("src/mentra/modeling/transformer.py", "src/mentra/tokenization/byte.py",
                 "src/mentra/training/lessons.py", "src/mentra/artifacts/checkpoints.py"):
        assert path in pin["files"]
    assert preservation_errors(ROOT, pin["files"]) == []


def test_accepted_f1_identity_is_unchanged():
    manifest = json.loads((ROOT / MANIFEST_PATH).read_text(encoding="utf-8"))
    accepted, = manifest["accepted_checkpoints"]
    assert accepted["id"] == "F1/CODE-20261112"
    assert accepted["parent"] is None
    assert accepted["file_sha256"] == "26dfe6a9c590b5e730069aee0966d4ca0458da92dcc11bdeb7a6b610a1cc6623"
    assert accepted["model_weights_sha256"] == "ee76ca7a59cfdcde92a3bbd43709e11ef76e09e5f0bd8c1e2ede3a2f52a325ea"
    # The binary is external. This verifies the record, not possession of weights.


@pytest.mark.parametrize("mutation", ["change", "delete"])
def test_preservation_detects_changed_or_missing_evidence(tmp_path, mutation):
    path = tmp_path / "evidence.json"
    path.write_bytes(b"original\n")
    expected = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()}
    if mutation == "change":
        path.write_bytes(b"replacement\n")
    else:
        path.unlink()
    assert preservation_errors(tmp_path, expected) == [
        f"{'changed' if mutation == 'change' else 'missing'}:{path.name}"
    ]


def test_preservation_allows_windows_text_checkout(tmp_path):
    path = tmp_path / "evidence.json"
    path.write_bytes(b"original\r\n")
    assert preservation_errors(tmp_path, {path.name: hashlib.sha256(b"original\n").hexdigest()}) == []
