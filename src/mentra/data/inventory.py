"""Coverage from real manifest files, never inferred from directory names."""
from __future__ import annotations

import json
from pathlib import Path

from .lessons import Lesson, PARTITIONS


def inventory(root: str | Path) -> dict:
    root = Path(root)
    paths = [root] if root.is_file() else sorted(root.rglob("*.json"))
    rows = []
    for path in paths:
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict) or raw.get("schema") != "mentra-exercise-lesson-v1":
                if path == root:
                    raise ValueError("unsupported lesson manifest; an existing lesson-card pack needs explicit conversion")
                continue
            row = {key: raw.get(key) for key in ("id", "title", "skill", "grade", "stage", "subject", "prerequisites")}
            row.update(path=str(path), counts={p: 0 for p in PARTITIONS}, problems=[], checksum=None, loadable=False)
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
            rows.append(row)
        except (ValueError, OSError) as error:
            rows.append({"path": str(path), "status": "invalid", "problems": [str(error)], "loadable": False})
    return {"schema": "mentra-lesson-inventory-v1", "lessons": rows, "ready": sum(r["loadable"] for r in rows),
            "note": "Only validated exercise manifests count; lesson cards/directories do not establish coverage."}
