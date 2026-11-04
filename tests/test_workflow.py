"""Artifact integrity, no accidental overwrite and experiment provenance tests."""

import hashlib
import json
import zipfile
from pathlib import Path

import pytest

from mentra.workflow import bundle, digest, execute, inventory, verify_bundle


def test_bundle_is_incremental_and_references_base_by_hash(tmp_path):
    (tmp_path / "checkpoints").mkdir()
    (tmp_path / "reports").mkdir()
    (tmp_path / "checkpoints" / "base.pt").write_bytes(b"known old weights")
    (tmp_path / "checkpoints" / "new.pt").write_bytes(b"new weights")
    (tmp_path / "reports" / "new.json").write_text('{"test": 17}')
    archive = tmp_path / "delta.zip"
    m = bundle(tmp_path, archive, ["checkpoints/new.pt", "reports/new.json"],
               base_checkpoint="checkpoints/base.pt")
    assert m["base_checkpoint"]["sha256"] == hashlib.sha256(b"known old weights").hexdigest()
    with zipfile.ZipFile(archive) as z:
        assert "checkpoints/base.pt" not in z.namelist()
        assert len(z.namelist()) == 3
    assert verify_bundle(archive, base_root=tmp_path)["files"] == m["files"]
    (tmp_path / "checkpoints" / "base.pt").write_bytes(b"tampered old weights")
    with pytest.raises(ValueError, match="base checkpoint checksum"):
        verify_bundle(archive, base_root=tmp_path)
    with pytest.raises(FileExistsError):
        bundle(tmp_path, archive, ["checkpoints/new.pt"])


def test_bundle_rejects_traversal_symlinks_and_base_copy(tmp_path):
    (tmp_path / "checkpoints").mkdir()
    (tmp_path / "checkpoints" / "new.pt").write_bytes(b"checkpoint")
    (tmp_path / "reports").mkdir()
    (tmp_path / "reports" / "outside.json").symlink_to(tmp_path / "checkpoints" / "new.pt")
    for name in ("../outside.pt", "/tmp/outside.pt", "checkpoints/../../bad.pt", "reports/outside.json"):
        with pytest.raises((ValueError, FileNotFoundError)):
            bundle(tmp_path, tmp_path / "o.zip", [name])
    with pytest.raises(ValueError):
        bundle(tmp_path, tmp_path / "o.zip", ["checkpoints/new.pt"], base_checkpoint="checkpoints/new.pt")


def test_verify_rejects_tampering_and_undeclared_file(tmp_path):
    (tmp_path / "reports").mkdir()
    (tmp_path / "reports" / "a.json").write_text("{}")
    archive = tmp_path / "good.zip"
    bundle(tmp_path, archive, ["reports/a.json"])
    with zipfile.ZipFile(archive) as z:
        manifest = z.read("artifact_manifest.json")
    changed = tmp_path / "changed.zip"
    with zipfile.ZipFile(changed, "w") as z:
        z.writestr("reports/a.json", b"modified report")
        z.writestr("artifact_manifest.json", manifest)
    with pytest.raises(ValueError, match="digest"):
        verify_bundle(changed)
    with zipfile.ZipFile(changed, "a") as z:
        z.writestr("extra.txt", "surprise")
    with pytest.raises(ValueError, match="manifest"):
        verify_bundle(changed)


def test_inventory_sha_and_counts(tmp_path):
    (tmp_path / "checkpoints").mkdir()
    (tmp_path / "reports").mkdir()
    (tmp_path / "checkpoints" / "mentra-v0.3.pt").write_bytes(b"old official")
    (tmp_path / "reports" / "history.json").write_text("{}")
    result = inventory(tmp_path)
    assert result["official_checkpoint"]["exists"]
    assert result["official_checkpoint"]["sha256"] == digest(tmp_path / "checkpoints/mentra-v0.3.pt")
    assert result["reports"]["files"] == 1


def test_run_dry_run_checks_inputs_and_never_overwrites(tmp_path):
    (tmp_path / "checkpoints").mkdir()
    (tmp_path / "checkpoints" / "base.pt").write_bytes(b"old source")
    opts = dict(name="contrastive", run_id="trial001", init_from="checkpoints/base.pt",
                report="reports/experiment.json", output="checkpoints/trial001", extra=["--", "--steps", "2"],
                dry_run=True)
    result = execute(tmp_path, **opts)
    assert result["status"] == "dry-run"
    assert result["module"] == "mentra.contrastive_curriculum"
    assert "--steps" in result["command"]
    assert not (tmp_path / "runs").exists()
    (tmp_path / "reports").mkdir()
    (tmp_path / "reports" / "experiment.json").write_text("{}")
    with pytest.raises(FileExistsError):
        execute(tmp_path, **opts)
    (tmp_path / "reports" / "experiment.json").unlink()
    with pytest.raises(ValueError):
        execute(tmp_path, **{**opts, "extra": ["--report", "overridden.json"]})


def test_run_rejects_reused_run_id_and_output_dir(tmp_path):
    (tmp_path / "checkpoints").mkdir()
    (tmp_path / "checkpoints" / "base.pt").write_bytes(b"weights")
    opts = dict(name="contrastive", run_id="testrun", init_from="checkpoints/base.pt",
                report="reports/test.json", output="checkpoints/next", extra=[], dry_run=True)
    (tmp_path / "runs" / "testrun").mkdir(parents=True)
    with pytest.raises(FileExistsError):
        execute(tmp_path, **opts)
    (tmp_path / "runs" / "testrun").rmdir()
    (tmp_path / "checkpoints" / "next").mkdir()
    (tmp_path / "checkpoints" / "next" / "prev.pt").write_bytes(b"not allowed")
    with pytest.raises(FileExistsError):
        execute(tmp_path, **opts)
