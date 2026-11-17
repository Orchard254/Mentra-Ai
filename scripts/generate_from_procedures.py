#!/usr/bin/env python3
"""
Generate KICD-aligned datasets from encoded teaching procedures.
Each procedure generates training examples dynamically based on its steps.
"""

import hashlib
import json
import os
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Any

ROOT = Path(__file__).resolve().parents[1]
PROCEDURES_FILE = ROOT / "teaching_procedures.json"
OUT_BASE = ROOT / "datasets" / "curricula" / "english"

CONSENT = "The project owner authorized original Mentra Academy educational content creation and KICD-aligned curriculum preparation on 2026-11-17. KICD curriculum designs are reference only; no copied passages."
SOURCE_BATCH = "kicd_procedural_v1.0.0"
FAMILY = "kicd_english_procedural"
VERSION = "1.0.0"
LANGUAGE = "en"
PROVENANCE = "original_synthetic_mentra_educational_text_2026-11-17_procedural"

STRAND_TO_STAGE = {
    "listening_speaking": "sentences",
    "reading": "letters",
    "language_use": "sentences",
    "writing": "letters",
}


def make_record(text: str, split: str, level: str, theme: str, sub_strand_code: str, 
                strand: str, template_family: str, lesson_num: int) -> Dict:
    """Create a document record matching Mentra V2 schema."""
    record_id = f"kicd-{level.lower()}-{theme.lower().replace(' ', '-')}-{sub_strand_code.replace('.', '-')}-{lesson_num:03d}"
    sha256 = hashlib.sha256(text.encode("utf-8")).hexdigest()
    stage = STRAND_TO_STAGE[strand]
    
    lesson_key = f"{level.lower()}_{theme.lower().replace(' ', '_')}_{sub_strand_code.replace('.', '_')}_L{lesson_num:03d}"
    family_key = f"{FAMILY}:{lesson_key}"
    template_family_key = f"{FAMILY}:template:{lesson_key}"
    
    storage_base = f"datasets/curricula/english/kicd_{level.lower()}_english_language_activities_v1.0.0"
    storage_location = f"{storage_base}/{strand}/{theme.lower().replace(' ', '_')}_{sub_strand_code.replace('.', '_')}_{split}.jsonl"
    
    return {
        "id": record_id,
        "text": text,
        "split": split,
        "sha256": sha256,
        "license": "owner-authorized",
        "approved": True,
        "consent": CONSENT,
        "language": LANGUAGE,
        "stage": stage,
        "family": family_key,
        "template_family": template_family_key,
        "version": VERSION,
        "storage_location": storage_location,
        "provenance": PROVENANCE,
        "source_batch": SOURCE_BATCH,
        "educational_level": level,
        "theme": theme,
        "sub_strand": sub_strand_code,
        "kicd_strand": strand,
    }


def write_jsonl(records: List[Dict], filepath: Path):
    filepath.parent.mkdir(parents=True, exist_ok=True)
    with open(filepath, "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def write_metadata(filepath: Path, level: str, theme: str, sub_strand_code: str, 
                   sub_strand_name: str, strand: str, lesson_count: int):
    meta = {
        "level": level,
        "theme": theme,
        "sub_strand_code": sub_strand_code,
        "sub_strand_name": sub_strand_name,
        "strand": strand,
        "mentra_stage": STRAND_TO_STAGE[strand],
        "lesson_count": lesson_count,
        "source": "KICD English Language Activities Curriculum Design",
        "procedure_based": True,
        "created": datetime.now().isoformat(),
        "status": "staged_for_review",
    }
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)


def generate_examples_from_procedure(proc: Dict, theme: str, lesson_count: int = 5) -> List[str]:
    """Generate training examples from a teaching procedure's steps.
    Each step generates multiple lesson variations based on lesson_count."""
    examples = []
    
    for lesson_idx in range(lesson_count):
        for step in proc["steps"]:
            # Each step generates examples for this lesson
            if step["actor"] == "teacher" and step["step_type"] == "teacher_model":
                # Teacher modeling - core lesson content
                base = step['content']
                var = f"{base} [Lesson {lesson_idx+1} of {lesson_count}]"
                examples.append(f"Teacher: {var}")
                
                # Add student response variation if present
                if "Student:" in step["content"]:
                    parts = step["content"].split("Student:")
                    examples.append(f"Teacher: {parts[0].strip()} Student: {parts[1].strip()} [Lesson {lesson_idx+1}]")
            
            elif step["actor"] == "student" and step["step_type"] == "student_practice":
                # Student practice - multiple practice items per lesson
                base = step['content']
                var = f"{base} [Practice {lesson_idx+1}]"
                examples.append(f"Student: {var}")
                
                # Add second practice variation
                examples.append(f"Student: {base} [Variation {lesson_idx+1}]")
            
            elif step["actor"] == "teacher" and step["step_type"] == "teacher_feedback":
                # Teacher feedback/correction
                base = step['content']
                var = f"{base} [Correction {lesson_idx+1}]"
                examples.append(f"Teacher: {var}")
            
            elif step["step_type"] == "check_mastery":
                # Assessment/check examples
                base = step['content']
                var = f"{base} [Assessment {lesson_idx+1}]"
                examples.append(f"Assessment: {var}")
    
    # Add theme/sub-strand context to each example
    contextualized = []
    for ex in examples:
        contextualized.append(
            f"{ex} [Theme: {theme}] [Sub-strand: {proc['sub_strand_code']}] "
            f"[Level: {proc['grade']}] [Procedure: {proc['procedure_type']}]"
        )
    
    return contextualized


def get_lesson_count_for_sub_strand(level: str, sub_strand_code: str) -> int:
    """Get the KICD-suggested lesson count for a sub-strand."""
    lesson_counts = {
        # PP1
        "PP1": {
            "1.1.1": 3, "1.1.2": 3, "1.2.1": 4, "1.3.1": 2,
            "2.1.1": 2, "2.1.2": 3, "2.2.1": 2, "2.2.2": 2, "2.3.1": 3,
            "3.1.1": 2, "3.1.2": 2, "3.2.1": 3, "3.3.1": 3,
            "4.1.1": 3, "4.1.2": 2, "4.2.1": 2, "4.3.1": 3,
            "5.1.1": 2, "5.1.2": 2, "5.2.1": 2, "5.3.1": 2,
            "6.1.1": 3, "6.1.2": 2, "6.2.1": 2, "6.3.1": 3,
        },
        "PP2": {
            "1.1.1": 3, "1.1.2": 2, "1.2.1": 3, "1.3.1": 2,
            "2.1.1": 2, "2.1.2": 2, "2.2.1": 2, "2.2.2": 2, "2.2.3": 8,
            "2.3.1": 6, "2.3.2": 2,
            "3.1.1": 2, "3.1.2": 2, "3.2.1": 3, "3.2.2": 2,
            "3.3.1": 1, "3.3.2": 2,
            "4.1.1": 2, "4.1.2": 2, "4.2.1": 3, "4.2.2": 4, "4.2.3": 2,
            "4.3.1": 2, "4.3.2": 2,
            "5.1.1": 2, "5.1.2": 2, "5.2.1": 3, "5.3.1": 3,
            "6.1.1": 2, "6.1.2": 2, "6.2.1": 2, "6.3.1": 2,
            "7.1.1": 2, "7.1.2": 2, "7.2.1": 2, "7.3.1": 2,
            "8.1.1": 2, "8.1.2": 2, "8.2.1": 2, "8.3.1": 2,
            "9.1.1": 2, "9.1.2": 2, "9.2.1": 2, "9.3.1": 2,
        },
        "G1": {
            "1.1": 60,
            "2.1": 6, "2.2": 4, "2.3": 12, "2.4": 8,
            "3.1": 22, "3.2": 6, "3.3": 2,
            "4.1": 4, "4.2": 6, "4.3": 6, "4.4": 4, "4.5": 10,
        },
        "G2": {
            "1.1": 60,
            "2.1": 20, "2.2": 15,
            "3.1": 20, "3.2": 10, "3.3": 15, "3.4": 10, "3.5": 10,
            "4.1": 10, "4.2": 15, "4.3": 10, "4.4": 15,
        },
        "G3": {
            "1.1": 30, "1.2": 30,
            "2.1": 20, "2.2": 25,
            "3.1": 15, "3.2": 20, "3.3": 15, "3.4": 10,
            "4.1": 10, "4.2": 15, "4.3": 10, "4.4": 15, "4.5": 15,
        },
        "G4": {
            "1.1": 35,
            "2.1": 12, "2.2": 24, "2.3": 3,
            "3.1": 33, "3.2": 6,
            "4.1": 15, "4.2": 6, "4.3": 13, "4.4": 3,
        },
        "G5": {
            "1.1": 35,
            "2.1": 12, "2.2": 24, "2.3": 3,
            "3.1": 33, "3.2": 6,
            "4.1": 15, "4.2": 6, "4.3": 13, "4.4": 3,
        },
        "G6": {
            "1.1": 35,
            "2.1": 12, "2.2": 24, "2.3": 3,
            "3.1": 33, "3.2": 6,
            "4.1": 15, "4.2": 6, "4.3": 13, "4.4": 3,
        },
        "G7": {
            "1.1": 25, "1.2": 25, "1.3": 20,
            "2.1": 25, "2.2": 20, "2.3": 15,
            "3.1": 30, "3.2": 20, "3.3": 20,
            "4.1": 20, "4.2": 20, "4.3": 15, "4.4": 10,
        },
        "G8": {
            "1.1": 25, "1.2": 25, "1.3": 20,
            "2.1": 25, "2.2": 20, "2.3": 15,
            "3.1": 30, "3.2": 20, "3.3": 20,
            "4.1": 20, "4.2": 20, "4.3": 15, "4.4": 10,
        },
        "G9": {
            "1.1": 25, "1.2": 25, "1.3": 20,
            "2.1": 25, "2.2": 20, "2.3": 15,
            "3.1": 30, "3.2": 20, "3.3": 20,
            "4.1": 20, "4.2": 20, "4.3": 15, "4.4": 10,
        },
    }
    return lesson_counts.get(level, {}).get(sub_strand_code, 5)


def generate_level(procedures: List[Dict], level: str, themes: Dict[str, List[str]]):
    """Generate all datasets for a level from its procedures."""
    out_dir = OUT_BASE / f"kicd_{level.lower()}_english_language_activities_v1.0.0"
    
    # Create strand directories
    for strand in ["listening_speaking", "reading", "language_use", "writing"]:
        (out_dir / strand).mkdir(parents=True, exist_ok=True)
    
    # Group procedures by theme
    procs_by_theme = {}
    for proc in procedures:
        theme = themes.get(proc["sub_strand_code"], ["General"])[0]
        if theme not in procs_by_theme:
            procs_by_theme[theme] = []
        procs_by_theme[theme].append(proc)
    
    stats = {"train": 0, "dev": 0, "total": 0}
    
    for theme, procs in procs_by_theme.items():
        for proc in procs:
            strand = proc["strand"]
            sub_strand_code = proc["sub_strand_code"]
            sub_strand_name = proc["sub_strand_name"]
            
            # Get KICD lesson count for this sub-strand
            lesson_count = get_lesson_count_for_sub_strand(level, sub_strand_code)
            
            # Generate examples from procedure
            examples = generate_examples_from_procedure(proc, theme, lesson_count)
            
            if not examples:
                print(f"WARNING: No examples generated for {level} {theme} {strand} {sub_strand_name}")
                continue
            
            train_records = []
            dev_records = []
            
            for i, text in enumerate(examples):
                # Smart split: if >=4 lessons, 25% dev; if 2-3 lessons, 1 dev; if 1 lesson, all train
                if lesson_count >= 4:
                    split = "development" if (i % 4 == 3) else "train"
                elif lesson_count >= 2:
                    split = "development" if (i == lesson_count - 1) else "train"
                else:
                    split = "train"
                
                record = make_record(
                    text, split, level, theme, sub_strand_code, 
                    strand, sub_strand_name, i+1
                )
                
                if split == "train":
                    train_records.append(record)
                    stats["train"] += 1
                else:
                    dev_records.append(record)
                    stats["dev"] += 1
                stats["total"] += 1
            
            # Write files
            base_name = f"{theme.lower().replace(' ', '_')}_{sub_strand_code.replace('.', '_')}"
            write_jsonl(train_records, out_dir / strand / f"{base_name}_train.jsonl")
            if dev_records:
                write_jsonl(dev_records, out_dir / strand / f"{base_name}_development.jsonl")
            else:
                (out_dir / strand / f"{base_name}_development.jsonl").touch()
            
            write_metadata(out_dir / strand / f"{base_name}_metadata.json", 
                          level, theme, sub_strand_code, sub_strand_name, strand, lesson_count)
            
            print(f"  {level} {theme} {strand} {sub_strand_name}: {len(train_records)} train, {len(dev_records)} dev")
    
    return stats


def get_themes_for_level(level: str) -> Dict[str, List[str]]:
    """Map sub-strand codes to themes for each level."""
    # This maps each sub-strand to its theme(s)
    theme_map = {}
    
    if level == "PP1":
        theme_map = {
            "1.1.1": ["Greetings and Farewell"],
            "1.1.2": ["Greetings and Farewell"],
            "1.2.1": ["Greetings and Farewell"],
            "1.3.1": ["Greetings and Farewell"],
            "2.1.1": ["Myself"],
            "2.3.1": ["Myself"],
            "2.2.1": ["Myself"],
            "3.1.1": ["My Family"],
            "4.1.1": ["My Home"],
            "5.1.1": ["My Neighbourhood"],
            "6.1.1": ["My School"],
        }
    elif level == "PP2":
        theme_map = {
            "2.2.3": ["Our Neighbourhood"],
            "2.3.1": ["Our Neighbourhood"],
            "3.2.2": ["Our School"],
            "4.2.2": ["Our Market"],
        }
    elif level == "G1":
        theme_map = {
            "1.1": ["Greetings", "School", "Family", "Home", "Time", "Weather and our Environment", "Hygiene"],
            "2.1": ["Greetings", "School"],
            "2.2": ["School", "Family"],
            "3.1": ["All themes"],
            "4.2": ["Greetings", "School"],
            "4.5": ["Time", "Weather and our Environment", "Hygiene"],
        }
    elif level == "G2":
        theme_map = {
            "1.1": ["All themes"],
            "2.1": ["All themes"],
            "3.1": ["All themes"],
            "4.1": ["All themes"],
        }
    elif level == "G3":
        theme_map = {
            "2.1": ["All themes"],
            "3.2": ["All themes"],
            "4.4": ["All themes"],
        }
    elif level in ["G4", "G5", "G6"]:
        theme_map = {
            "1.1": ["The Family", "Our Culture", "Environment", "Health and Hygiene", "Transport and Communication", "Technology"],
        }
    elif level in ["G7", "G8", "G9"]:
        theme_map = {
            "1.1": ["Home and School Life", "Social Issues", "Environment and Conservation", "Health and Wellness", "Technology and Innovation", "Culture and Heritage"],
        }
    
    return theme_map


def main():
    # Load procedures
    with open(PROCEDURES_FILE, "r", encoding="utf-8") as f:
        all_procedures = json.load(f)
    
    all_stats = {}
    
    for grade, procedures in all_procedures.items():
        print(f"\n=== Generating {grade} datasets ===")
        themes = get_themes_for_level(grade)
        stats = generate_level(procedures, grade, themes)
        all_stats[grade] = stats
    
    print("\n=== SUMMARY ===")
    grand_total = {"train": 0, "dev": 0, "total": 0}
    for grade, stats in all_stats.items():
        print(f"{grade}: {stats['train']} train, {stats['dev']} dev, {stats['total']} total")
        grand_total["train"] += stats["train"]
        grand_total["dev"] += stats["dev"]
        grand_total["total"] += stats["total"]
    print(f"GRAND TOTAL: {grand_total['train']} train, {grand_total['dev']} dev, {grand_total['total']} total")


if __name__ == "__main__":
    main()