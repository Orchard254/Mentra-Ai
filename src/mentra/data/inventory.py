"""Coverage from real manifest files, never inferred from directory names."""
from __future__ import annotations

import json
from pathlib import Path

from ..artifacts.checkpoints import file_sha256
from ..tokenization.bpe import digest
from .lessons import Exercise, Lesson, PARTITIONS, check_leakage


def inventory(root: str | Path) -> dict:
    root = Path(root)
    paths = [root] if root.is_file() else sorted(root.rglob("*.json"))
    rows = []
    for path in paths:
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(raw, dict) and raw.get("schema_version") == "mentra.attempt_first.pack.v1":
                rows.extend(card_inventory(path, raw))
                continue
            if not isinstance(raw, dict) or raw.get("schema") != "mentra-exercise-lesson-v1":
                if path == root or path.name == "manifest.json":
                    raise ValueError("unsupported lesson manifest; an existing lesson-card pack needs explicit conversion")
                continue
            row = {key: raw.get(key) for key in ("id", "title", "skill", "grade", "stage", "subject", "prerequisites")}
            row.update(path=str(path), counts={p: 0 for p in PARTITIONS}, problems=[], checksum=None, loadable=False)
            present, checked, preflight_errors = {}, [], []
            if isinstance(raw.get("data"), dict):
                for partition, relative in raw["data"].items():
                    if partition not in PARTITIONS or not isinstance(relative, str):
                        continue
                    source = (path.parent / relative).resolve()
                    if source.is_relative_to(path.parent.resolve()) and source.is_file():
                        present[partition] = file_sha256(source)
                        lines = source.read_text(encoding="utf-8").splitlines()
                        row["counts"][partition] = len(lines)
                        for index, line in enumerate(lines, 1):
                            try:
                                checked.append(Exercise.parse(json.loads(line), partition))
                            except (ValueError, TypeError) as error:
                                preflight_errors.append(f"{source}:{index}: {error}")
            try:
                check_leakage(checked)
            except ValueError as error:
                preflight_errors.append(str(error))
            row["checksum"] = digest({"manifest": raw, "present_files": present})
            try:
                lesson = Lesson.load(path, require_ready=False)
                row["counts"] = {p: len(lesson.split(p)) for p in PARTITIONS}
                row["checksum"] = lesson.sha256
                row["problems"] = [f"missing {p} examples" for p, n in row["counts"].items() if not n]
                row["status"] = "partial" if row["problems"] else "ready"
                row["loadable"] = not row["problems"]
                row["warnings"] = lesson.warnings
            except FileNotFoundError as error:
                row.update(status="missing", problems=[str(error)])
            except (ValueError, TypeError, KeyError) as error:
                row.update(status="invalid", problems=[str(error)])
            if preflight_errors:
                row.update(status="invalid", problems=list(dict.fromkeys(row["problems"] + preflight_errors)),
                           loadable=False)
            rows.append(row)
        except (ValueError, OSError) as error:
            rows.append({"path": str(path), "status": "invalid", "problems": [str(error)], "loadable": False})
    return {"schema": "mentra-lesson-inventory-v1", "lessons": rows, "ready": sum(r["loadable"] for r in rows),
            "note": "Only validated exercise manifests count; lesson cards/directories do not establish coverage."}


def card_inventory(path: Path, pack: dict) -> list[dict]:
    """Inventory existing unapproved cards honestly, without converting/approving labels."""
    files = pack["content_files"]
    loaded, hashes = {}, {}
    for key in ("lesson_cards", "guided_train", "independent_attempt_train", "public_development_unanswered"):
        source = (path.parent / files[key]).resolve()
        if not source.is_relative_to(path.parent.resolve()):
            raise ValueError("card pack path escapes manifest directory")
        loaded[key] = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines()]
        hashes[key] = file_sha256(source)
    for key in ("additional_train_banks", "public_scored_diagnostic_banks"):
        loaded[key] = []
        if not isinstance(files.get(key, []), list):
            raise ValueError(f"{key} must list real data paths")
        for relative in files.get(key, []):
            source = (path.parent / relative).resolve()
            if not source.is_relative_to(path.parent.resolve()):
                raise ValueError("expanded card pack path escapes manifest directory")
            loaded[key].extend(json.loads(line) for line in source.read_text(encoding="utf-8").splitlines())
            hashes[key + ":" + relative] = file_sha256(source)
    rows = []
    for card in loaded["lesson_cards"]:
        counts = {p: 0 for p in PARTITIONS}
        counts["train"] = sum(r["lesson_id"] == card["id"]
                              for key in ("guided_train", "independent_attempt_train", "additional_train_banks")
                              for r in loaded[key])
        counts["diagnostic"] = sum(r["lesson_id"] == card["id"] for r in loaded["public_scored_diagnostic_banks"])
        rows.append({"id": card["id"], "title": card["objective"], "skill": card["skill"],
                     "grade": card["school_grade_targets"], "stage": card["stage"], "subject": card["subject"],
                     "prerequisites": card["prerequisites"], "counts": counts, "status": "partial", "loadable": False,
                     "checksum": digest({"card": card, "files": hashes}), "path": str(path),
                     "problems": ["draft card pack is not an executable exercise manifest",
                                  "training authorization/educator verification not granted",
                                  "independent scored validation, transfer and protected exams missing"] +
                                 ([] if counts["diagnostic"] else ["scored diagnostic examples missing"]),
                     "diagnostic_status": "public visible keys; unapproved, never a protected examination",
                     "unanswered_public_probes": sum(r["lesson_id"] == card["id"]
                                                    for r in loaded["public_development_unanswered"])})
    return rows
