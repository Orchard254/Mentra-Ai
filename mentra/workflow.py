"""Lightweight, reproducible Mentra experiment orchestration.

This tool deliberately does not invent a new training framework: it executes
existing training modules, records timing/provenance, and bundles only newly
produced artifacts. Stable baseline checkpoints are referenced by hash rather
than repeatedly copied into every experiment archive.

Usage examples are in WORKFLOW.md. Run from the repository root.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import re
import subprocess
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

FORMAT = "mentra-incremental-artifacts-v1"
TRAINERS = {
    "copy": ("mentra.copy_curriculum", "output"),
    "span": ("mentra.span_curriculum", "output"),
    "syntax": ("mentra.syntax_curriculum", "output"),
    "compositional": ("mentra.compositional_curriculum", "output-dir"),
    "order": ("mentra.order_curriculum", "output-dir"),
    "contrastive": ("mentra.contrastive_curriculum", "output-dir"),
}
STABLE = "checkpoints/mentra-v0.3.pt"


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def relative_file(root: Path, supplied: str, *, require_exists: bool = True) -> tuple[str, Path]:
    """Only regular, non-symlinked files inside root are permitted."""
    if not supplied or "\\" in supplied:
        raise ValueError("Expected a project-relative file path")
    path = Path(supplied)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError("Artifact paths must be relative and stay inside the project")
    resolved = root.joinpath(path)
    candidate = root
    for part in path.parts:
        candidate = candidate / part
        if candidate.is_symlink():
            raise ValueError("Symlinked artifact paths are not permitted")
    if not resolved.resolve().is_relative_to(root.resolve()):
        raise ValueError("Artifact path escapes project root")
    if require_exists and (not resolved.is_file() or resolved.is_symlink()):
        raise FileNotFoundError(resolved)
    return path.as_posix(), resolved


def metadata(root: Path, name: str) -> dict:
    rel, file = relative_file(root, name)
    if not rel.startswith(("checkpoints/", "reports/", "runs/", "data/")):
        raise ValueError("Bundle only outputs in checkpoints/, reports/, runs/, or data/")
    return {"path": rel, "sha256": digest(file), "bytes": file.stat().st_size}


def bundle(root: Path, output: Path, filenames: list[str], *, base_checkpoint: str | None = None) -> dict:
    root = root.resolve()
    if not filenames:
        raise ValueError("At least one new checkpoint/report file is required")
    files = [metadata(root, name) for name in filenames]
    paths = [item["path"] for item in files]
    if len(paths) != len(set(paths)):
        raise ValueError("Duplicate artifact paths")
    base = metadata(root, base_checkpoint) if base_checkpoint else None
    if base and base["path"] in paths:
        raise ValueError("The base checkpoint must be referenced, not repackaged")
    if not any(name.startswith("checkpoints/") or name.startswith("reports/") for name in paths):
        raise ValueError("Archive must include a new checkpoint or experiment report")
    manifest = {"format": FORMAT, "created_utc": now(), "base_checkpoint": base,
                "files": sorted(files, key=lambda x: x["path"])}
    output = output.resolve()
    if output.exists():
        raise FileExistsError(f"Archive already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        with zipfile.ZipFile(output, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
            for item in manifest["files"]:
                z.write(root / item["path"], arcname=item["path"])
            z.writestr("artifact_manifest.json", json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        verify_bundle(output)
    except Exception:
        output.unlink(missing_ok=True)
        raise
    return manifest


def verify_bundle(archive: Path, *, base_root: Path | None = None) -> dict:
    """Verify payload hashes; optionally verify the referenced base checkpoint too."""
    with zipfile.ZipFile(archive) as z:
        names = z.namelist()
        if len(names) != len(set(names)) or names.count("artifact_manifest.json") != 1:
            raise ValueError("Missing or duplicate manifest/archive entries")
        if any(name.startswith("/") or "\\" in name or ".." in PurePosixPath(name).parts
               or name.endswith("/") for name in names):
            raise ValueError("Unsafe archive member")
        manifest = json.loads(z.read("artifact_manifest.json"))
        if manifest.get("format") != FORMAT:
            raise ValueError("Unsupported artifact format")
        items = manifest.get("files")
        if not isinstance(items, list) or not items:
            raise ValueError("Empty or invalid manifest")
        declared = [item["path"] for item in items]
        if set(declared + ["artifact_manifest.json"]) != set(names) or len(declared) != len(set(declared)):
            raise ValueError("Archive contents do not match manifest")
        if base_root is not None and manifest.get("base_checkpoint") is not None:
            base = manifest["base_checkpoint"]
            if metadata(base_root.resolve(), base["path"])["sha256"] != base["sha256"]:
                raise ValueError("Referenced base checkpoint checksum differs")
        for item in items:
            member = item["path"]
            if not member.startswith(("checkpoints/", "reports/", "runs/", "data/")):
                raise ValueError("Unexpected artifact path")
            h = hashlib.sha256()
            total = 0
            with z.open(member) as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    h.update(chunk)
                    total += len(chunk)
            if h.hexdigest() != item["sha256"] or total != item["bytes"]:
                raise ValueError("Artifact digest/size mismatch: " + member)
        return manifest


def inventory(root: Path) -> dict:
    root = root.resolve()
    rows = {}
    for dirname in ("checkpoints", "reports", "runs"):
        folder = root / dirname
        entries = [p for p in folder.rglob("*") if p.is_file() and not p.is_symlink()] if folder.exists() else []
        rows[dirname] = {"files": len(entries), "bytes": sum(p.stat().st_size for p in entries)}
    stable = root / STABLE
    rows["official_checkpoint"] = {"path": STABLE, "exists": stable.is_file(),
                                   "sha256": digest(stable) if stable.is_file() else None}
    return rows


def execute(root: Path, *, name: str, run_id: str, init_from: str, report: str,
            output: str, extra: list[str], dry_run: bool = False) -> dict:
    """Execute only a known training module; never overwrite existing artifacts."""
    if name not in TRAINERS:
        raise ValueError("Unknown experiment: " + name)
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,64}", run_id):
        raise ValueError("Invalid run ID")
    root = root.resolve()
    source = metadata(root, init_from)
    if not source["path"].startswith("checkpoints/"):
        raise ValueError("Source must be in checkpoints/")
    report_rel, report_path = relative_file(root, report, require_exists=False)
    if not report_rel.startswith("reports/"):
        raise ValueError("Report must be under reports/")
    if report_path.exists():
        raise FileExistsError("Refusing to overwrite report: " + report_rel)
    module, flag = TRAINERS[name]
    if flag == "output":
        dest_rel, dest = relative_file(root, output, require_exists=False)
        if not dest_rel.startswith("checkpoints/") or dest.exists():
            raise ValueError("New output checkpoint must not exist and must be under checkpoints/")
    else:
        outpath = Path(output)
        if outpath.is_absolute() or ".." in outpath.parts or "\\" in output:
            raise ValueError("Unsafe output folder")
        dest = (root / outpath).resolve()
        if not dest.is_relative_to(root) or not outpath.as_posix().startswith("checkpoints/"):
            raise ValueError("Output directory must be under checkpoints/")
        if dest.exists() and any(dest.iterdir()):
            raise FileExistsError("Refusing to reuse populated output directory: " + output)
    run_dir = root / "runs" / run_id
    if run_dir.exists():
        raise FileExistsError("Run ID already exists: " + run_id)
    if extra and extra[0] == "--":
        extra = extra[1:]
    # Disallow user overrides of paths already recorded in the provenance manifest.
    protected = {"--init-from", "--report", "--output", "--output-dir"}
    if protected.intersection(extra) or any(v.split("=", 1)[0] in protected for v in extra):
        raise ValueError("Do not override managed input/output paths through --extra")
    command = [sys.executable, "-m", module, "--init-from", source["path"],
               "--report", report_rel, "--" + flag, output, *extra]
    proposed = {"format": "mentra-run-record-v1", "run_id": run_id,
                "module": module, "command": command,
                "python_version": sys.version.split()[0],
                "torch_version": importlib.metadata.version("torch"),
                "checkpoint": source,
                "report": report_rel, "output": output, "created_utc": now()}
    if dry_run:
        return {**proposed, "status": "dry-run"}
    run_dir.mkdir(parents=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    dest.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    with (run_dir / "training.log").open("w", encoding="utf-8") as log:
        completed = subprocess.run(command, cwd=root, stdout=log, stderr=subprocess.STDOUT,
                                   check=False, text=True)
    elapsed = round(time.monotonic() - started, 3)
    record = {**proposed, "status": "passed" if completed.returncode == 0 else "failed",
              "exit_code": completed.returncode, "elapsed_seconds": elapsed,
              "finished_utc": now(), "log": (run_dir / "training.log").relative_to(root).as_posix()}
    if completed.returncode == 0:
        if not report_path.is_file():
            record["status"] = "failed_missing_report"
        else:
            output_files = ([dest] if flag == "output" else sorted(dest.glob("*.pt")))
            if not output_files or not all(p.is_file() for p in output_files):
                record["status"] = "failed_missing_checkpoint"
            else:
                record["new_artifacts"] = [metadata(root, p.relative_to(root).as_posix())
                                           for p in [report_path, *output_files]]
    (run_dir / "run.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="action", required=True)
    status = modes.add_parser("inventory", help="Summarize stored checkpoint/report artifacts")
    status.add_argument("--root", default=".")
    runner = modes.add_parser("run", help="Execute one training module and capture a provenance record")
    runner.add_argument("--root", default=".")
    runner.add_argument("--experiment", choices=TRAINERS, required=True)
    runner.add_argument("--run-id", required=True)
    runner.add_argument("--init-from", required=True)
    runner.add_argument("--report", required=True)
    runner.add_argument("--output", required=True)
    runner.add_argument("--dry-run", action="store_true")
    runner.add_argument("extra", nargs=argparse.REMAINDER)
    package = modes.add_parser("bundle", help="Store only new weights, reports, and run records")
    package.add_argument("--root", default=".")
    package.add_argument("--archive", required=True)
    package.add_argument("--base-checkpoint")
    package.add_argument("--file", action="append", required=True)
    checker = modes.add_parser("verify", help="Verify bundle without extraction")
    checker.add_argument("archive")
    checker.add_argument("--root", help="Optional project root to verify referenced baseline checkpoint")
    args = parser.parse_args(argv)
    if args.action == "inventory":
        result = inventory(Path(args.root))
    elif args.action == "run":
        result = execute(Path(args.root), name=args.experiment, run_id=args.run_id,
                         init_from=args.init_from, report=args.report, output=args.output,
                         extra=args.extra, dry_run=args.dry_run)
    elif args.action == "bundle":
        result = bundle(Path(args.root), Path(args.archive), args.file,
                        base_checkpoint=args.base_checkpoint)
    else:
        result = verify_bundle(Path(args.archive), base_root=Path(args.root) if args.root else None)
    print(json.dumps(result, indent=2))
    return 0 if not isinstance(result, dict) or result.get("status") not in (
        "failed", "failed_missing_report", "failed_missing_checkpoint") else 1


if __name__ == "__main__":
    raise SystemExit(main())
