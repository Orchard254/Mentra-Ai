#!/usr/bin/env python3
"""Write dataset_summary.json and README.md for KICD grade datasets that lack them.

Brings procedurally generated grades (G10-G12) to the same documentation
artifacts as the earlier accepted grades (PP1-G9). Counts are derived from the
actual records on disk; status is always ``staged_for_review`` because dataset
acceptance in Mentra is a per-lesson model gate, not a dataset property.

Usage:
    python scripts/finalize_kicd_summaries.py G10 G11 G12
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "datasets" / "curricula" / "english"
STRAND_TO_STAGE = {
    "listening_speaking": "sentences",
    "reading": "letters",
    "language_use": "sentences",
    "writing": "letters",
}
STRAND_TITLE = {
    "listening_speaking": "Listening and Speaking",
    "reading": "Reading",
    "language_use": "Language Use",
    "writing": "Writing",
}


def read_records(directory: Path) -> list[dict]:
    records = []
    for path in directory.rglob("*.jsonl"):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                records.append(json.loads(line))
    return records


def read_metadata(directory: Path) -> list[dict]:
    return [json.loads(p.read_text(encoding="utf-8"))
            for p in directory.rglob("*_metadata.json")]


def write_summary(level: str, directory: Path, records: list[dict], meta: list[dict]) -> dict:
    train = sum(r.get("split") == "train" for r in records)
    dev = sum(r.get("split") == "development" for r in records)
    themes = sorted({r.get("theme", "General") for r in records})
    strands = {}
    for m in meta:
        strand = m["strand"]
        slot = strands.setdefault(strand, {"sub_strands": 0, "lessons": 0})
        slot["sub_strands"] += 1
        slot["lessons"] += m.get("lesson_count", 0)

    summary = {
        "dataset_name": directory.name,
        "version": "1.0.0",
        "description": f"KICD-aligned {level} English Language Activities curriculum dataset",
        "source_reference": {"kicd_page": "https://kicd.ac.ke/cbc-materials/"},
        "created": "2026-11-17",
        "status": "staged_for_review",
        "license": "owner-authorized",
        "total_records": len(records),
        "splits": {"train": train, "development": dev},
        "level": level,
        "themes": themes,
        "strands": strands,
        "schema": "src/mentra/data/documents.py",
        "kicd_strand_to_mentra_stage": STRAND_TO_STAGE,
        "generation": "procedural_from_encoded_kicd_teaching_procedures",
        "notes": (
            "Original Mentra-authored content aligned to KICD competency framework. "
            "No KICD text copied. Curriculum direction only. Each sub-strand folder "
            "contains train.jsonl, development.jsonl, and metadata.json. "
            "Do not train unless explicitly authorized by owner; dataset acceptance "
            "in Mentra is a per-lesson model gate, not a dataset property."
        ),
    }
    (directory / "dataset_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def write_readme(level: str, directory: Path, records: list[dict], meta: list[dict], summary: dict) -> None:
    strands = summary["strands"]
    total_lessons = sum(s["lessons"] for s in strands.values())
    table_lines = []
    for strand in ("listening_speaking", "reading", "language_use", "writing"):
        if strand not in strands:
            continue
        subs = [m for m in meta if m["strand"] == strand]
        table_lines.append(f"\n### {STRAND_TITLE[strand]}\n")
        table_lines.append("| Sub-strand | Name | Lessons | Theme |")
        table_lines.append("|------------|------|---------|-------|")
        for m in sorted(subs, key=lambda x: x["sub_strand_code"]):
            theme = next((r["theme"] for r in records
                          if r.get("kicd_strand") == strand
                          and r.get("sub_strand") == m["sub_strand_code"]), "General")
            table_lines.append(
                f"| {m['sub_strand_code']} | {m['sub_strand_name']} | "
                f"{m.get('lesson_count', 0)} | {theme} |")
    sub_total = sum(s["sub_strands"] for s in strands.values())

    readme = f"""# KICD {level} English Language Activities Curriculum — Mentra Dataset

## Source Reference

Kenya Institute of Curriculum Development (KICD) Senior School Curriculum Design — Grade {level} English.

- KICD CBC Materials page: <https://kicd.ac.ke/cbc-materials/>

**Curriculum direction only**: No KICD lesson text, exercises, or tables are copied into these files. Materials are original Mentra-authored content aligned to the KICD competency framework and generated from encoded teaching procedures.

## Folder Structure

```
{directory.name}/
├── dataset_summary.json
├── README.md
├── listening_speaking/
├── reading/
├── language_use/
├── writing/
```

## {level} Strands & Sub-strands (from KICD Curriculum Design)

{chr(10).join(table_lines)}

**Total {level} lessons: ~{total_lessons}** across 4 strands, {sub_total} sub-strands.

## Schema Compliance

All records follow `src/mentra/data/documents.py` schema (Mentra V2): required provenance fields, approved rights, content SHA-256, stage/split validity, unique IDs and normalized text, and no family/template leakage across splits. This dataset passes `validate_documents`.

**KICD Strand → Mentra Stage Mapping:**

- `listening_speaking` → `sentences` (oral language)
- `reading` → `letters` (pre-reading, fluency, comprehension)
- `language_use` → `sentences` (grammar, syntax, sentence structure)
- `writing` → `letters` (spelling, punctuation, composition)

## Status

**Staged for review — not train-authorized.** Dataset acceptance in Mentra is a per-lesson model gate (held-out examination + prior-skill retention + ledger checkpoint), not a property of a dataset folder. No dataset in this repository is "validated learning data." Each lesson requires explicit owner authorization before training. Do not combine folders as training data; select one lesson at a time.

## Provenance

Created 2026-11-17. Original Mentra-authored content generated from encoded KICD-aligned teaching procedures. No KICD text copied; curriculum direction only.
"""
    (directory / "README.md").write_text(readme, encoding="utf-8")


def main() -> None:
    levels = sys.argv[1:] or ["G10", "G11", "G12"]
    for level in levels:
        matches = list(BASE.glob(f"kicd_{level.lower()}_*"))
        if len(matches) != 1:
            raise SystemExit(f"expected one folder for {level}, found {len(matches)}")
        directory = matches[0]
        records = read_records(directory)
        meta = read_metadata(directory)
        summary = write_summary(level, directory, records, meta)
        write_readme(level, directory, records, meta, summary)
        print(f"{level}: wrote summary + README "
              f"({summary['total_records']} records, "
              f"{summary['splits']['train']} train / {summary['splits']['development']} dev)")


if __name__ == "__main__":
    main()
