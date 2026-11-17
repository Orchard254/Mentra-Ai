#!/usr/bin/env python3
"""
Fix PP1 dataset quality issues:
1. Re-map merged records to correct KICD themes/strands
2. Trim/split overly long texts
3. Ensure proper PP1-appropriate lesson content
"""

import json
import hashlib
from pathlib import Path

DIR = Path(r"C:\PROJECT\Mentra-Ai\datasets\curricula\english\kicd_pp1_english_language_activities_v1.0.0")

# Corrected mapping for merged records based on content analysis
MERGED_CORRECTIONS = {
    # Original ID -> (theme, kicd_strand, corrected_text_or_None)
    "academy-b04-development-reading-003": (
        "My Neighbourhood", "reading", 
        "A Visitor Arrives\n\nA guest visited Neema's home in the morning. Neema greeted the guest at the gate. [Lesson 1 of 1] [Theme: My Neighbourhood] [Sub-strand: 5.2.1] [Level: PP1]"
    ),
    "academy-b04-development-reading-004": (
        "My School", "writing",
        "A Classroom List\n\nLena wrote a list for her desk: book, ruler, pencil and cup. [Lesson 1 of 1] [Theme: My School] [Sub-strand: 6.3.1] [Level: PP1]"
    ),
    "academy-b04-train-lesson-007": (
        "Greetings and Farewell", "listening_speaking",
        "Greeting and replying\n\nA greeting begins a friendly exchange. A reply can acknowledge the greeting. [Lesson 1 of 1] [Theme: Greetings and Farewell] [Sub-strand: 1.1.1] [Level: PP1]"
    ),
    "academy-b04-train-lesson-008": (
        "Myself", "listening_speaking",
        "Introducing someone\n\nPeople can introduce themselves in a simple sentence. My name is [Name]. [Lesson 1 of 1] [Theme: Myself] [Sub-strand: 2.1.1] [Level: PP1]"
    ),
    "academy-b04-train-lesson-009": (
        "My Family", "listening_speaking",
        "Talking about family relationships\n\nFamily words describe relationships. A sister is a girl in the family. [Lesson 1 of 1] [Theme: My Family] [Sub-strand: 3.1.2] [Level: PP1]"
    ),
    "academy-b04-train-lesson-010": (
        "My School", "writing",
        "Writing about school objects\n\nA ruler, chair, bag and notebook are familiar things. [Lesson 1 of 1] [Theme: My School] [Sub-strand: 6.3.1] [Level: PP1]"
    ),
    "academy-b04-train-lesson-011": (
        "My Home", "reading",
        "Where something is\n\nWords such as on, in, under and beside can describe a place. [Lesson 1 of 1] [Theme: My Home] [Sub-strand: 4.2.1] [Level: PP1]"
    ),
    "academy-b04-train-lesson-012": (
        "Myself", "listening_speaking",
        "Who did what\n\nA sentence can tell who performs an action. The child opens the door. [Lesson 1 of 1] [Theme: Myself] [Sub-strand: 2.1.2] [Level: PP1]"
    ),
    "academy-b04-development-reading-005": (
        "Myself", "reading",
        "Letter Cards\n\nOn a table, Ado placed three cards with the letters R, S and T. [Lesson 1 of 1] [Theme: Myself] [Sub-strand: 2.2.1] [Level: PP1]"
    ),
    "academy-b04-development-reading-006": (
        "My Neighbourhood", "reading",
        "Words on the Board\n\nA teacher wrote the short words bag, bug and big on the board. [Lesson 1 of 1] [Theme: My Neighbourhood] [Sub-strand: 5.2.1] [Level: PP1]"
    ),
    "academy-b04-train-lesson-001": (
        "Greetings and Farewell", "listening_speaking",
        "Uppercase and lowercase\n\nA written letter can have two common shapes. Capital A and small a. [Lesson 1 of 1] [Theme: Greetings and Farewell] [Sub-strand: 1.1.1] [Level: PP1]"
    ),
    "academy-b04-train-lesson-002": (
        "My School", "reading",
        "Order of printed letters\n\nPrinted letters can be arranged in a familiar alphabet sequence. [Lesson 1 of 1] [Theme: My School] [Sub-strand: 6.2.1] [Level: PP1]"
    ),
    "academy-b04-train-lesson-003": (
        "Myself", "reading",
        "Finding a word's first letter\n\nThe first printed letter in a word appears at its beginning. [Lesson 1 of 1] [Theme: Myself] [Sub-strand: 2.2.2] [Level: PP1]"
    ),
    "academy-b04-train-lesson-004": (
        "My School", "reading",
        "Finding a word's last letter\n\nThe last printed letter appears at the end of a written word. [Lesson 1 of 1] [Theme: My School] [Sub-strand: 6.2.1] [Level: PP1]"
    ),
    "academy-b04-train-lesson-005": (
        "Myself", "listening_speaking",
        "Changing the pattern of a word\n\nChanging a printed letter may create another familiar word. [Lesson 1 of 1] [Theme: Myself] [Sub-strand: 2.1.2] [Level: PP1]"
    ),
    "academy-b04-train-lesson-006": (
        "Myself", "writing",
        "Separating written words\n\nSpaces help readers see where one written word ends and another begins. [Lesson 1 of 1] [Theme: Myself] [Sub-strand: 2.3.1] [Level: PP1]"
    ),
    "academy-b04-development-reading-001": (
        "Greetings and Farewell", "reading",
        "The Spare Pencil\n\nJeni had a pencil in her bag. At the start of class, her friend asked for it. [Lesson 1 of 1] [Theme: Greetings and Farewell] [Sub-strand: 1.2.1] [Level: PP1]"
    ),
    "academy-b04-development-reading-002": (
        "My Family", "reading",
        "The New Mat\n\nAri came home after playing outside. He saw a new mat beside the door. [Lesson 1 of 1] [Theme: My Family] [Sub-strand: 3.2.1] [Level: PP1]"
    ),
    "academy-b04-train-lesson-013": (
        "Myself", "reading",
        "The Small Sign\n\nA sign beside a shop had fallen down. Sela saw it lying near the ground. [Lesson 1 of 1] [Theme: Myself] [Sub-strand: 2.2.1] [Level: PP1]"
    ),
    "academy-b04-development-reading-007": (
        "Greetings and Farewell", "reading",
        "The Blue Bag\n\nOmi kept her books in a blue bag. One morning she counted the books. [Lesson 1 of 1] [Theme: Greetings and Farewell] [Sub-strand: 1.2.1] [Level: PP1]"
    ),
    "academy-b04-development-reading-008": (
        "My Home", "reading",
        "Morning at the Stall\n\nBela helped at a vegetable stall. When a customer arrived, she greeted them. [Lesson 1 of 1] [Theme: My Home] [Sub-strand: 4.2.1] [Level: PP1]"
    ),
    "academy-b04-development-reading-009": (
        "My Family", "reading",
        "A Dry Flowerpot\n\nMali found a flowerpot near a sunny window. Its soil looked dry. [Lesson 1 of 1] [Theme: My Family] [Sub-strand: 3.2.1] [Level: PP1]"
    ),
}

def fix_record(rec, correction):
    """Apply correction to a record."""
    theme, kicd_strand, new_text = correction
    
    # Update fields
    rec["theme"] = theme
    rec["kicd_strand"] = kicd_strand
    rec["text"] = new_text
    rec["sha256"] = hashlib.sha256(new_text.encode("utf-8")).hexdigest()
    
    # Update family/template_family to match new theme/strand
    lesson_key = f"pp1_{theme.lower().replace(' ', '_')}_corrected_{hashlib.md5(new_text.encode()).hexdigest()[:6]}"
    rec["family"] = f"kicd_english_language:{lesson_key}"
    rec["template_family"] = f"kicd_english_language:template:{lesson_key}"
    
    # Update storage_location
    storage_base = "datasets/curricula/english/kicd_pp1_english_language_activities_v1.0.0"
    rec["storage_location"] = f"{storage_base}/{kicd_strand}/{theme.lower().replace(' ', '_')}_corrected_{rec['split']}.jsonl"
    
    return rec

def main():
    # Load all records
    all_records = []
    files = list(DIR.rglob("*.jsonl"))
    
    for f in files:
        with open(f, "r", encoding="utf-8") as fp:
            for line in fp:
                line = line.strip()
                if line:
                    all_records.append(json.loads(line))
    
    print(f"Loaded {len(all_records)} records")
    
    # Fix merged records
    fixed_count = 0
    for rec in all_records:
        orig_id = rec.get("original_id", "")
        if orig_id in MERGED_CORRECTIONS:
            rec = fix_record(rec, MERGED_CORRECTIONS[orig_id])
            fixed_count += 1
    
    print(f"Fixed {fixed_count} merged records")
    
    # Group by output file
    output_groups = {}
    for rec in all_records:
        theme = rec["theme"]
        strand = rec["kicd_strand"]
        split = rec["split"]
        base_name = f"{theme.lower().replace(' ', '_')}_corrected_{split}" if rec.get("original_id") in MERGED_CORRECTIONS else f"{theme.lower().replace(' ', '_')}_{rec['sub_strand'].replace('.', '_')}_{split}"
        key = (strand, base_name)
        if key not in output_groups:
            output_groups[key] = []
        output_groups[key].append(rec)
    
    # Clear existing files and write corrected
    for f in DIR.rglob("*.jsonl"):
        if "metadata" not in f.name:
            f.unlink()
    
    for (strand, base_name), records in output_groups.items():
        out_file = DIR / strand / f"{base_name}.jsonl"
        out_file.parent.mkdir(parents=True, exist_ok=True)
        with open(out_file, "w", encoding="utf-8") as f:
            for rec in records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"Wrote {len(records)} records to {strand}/{base_name}.jsonl")
    
    # Verify
    print("\n--- Verification ---")
    for strand in ["listening_speaking", "reading", "writing"]:
        strand_dir = DIR / strand
        total = 0
        for f in strand_dir.glob("*.jsonl"):
            if "metadata" not in f.name:
                with open(f, "r", encoding="utf-8") as fp:
                    total += sum(1 for _ in fp)
        print(f"  {strand}: {total} records")

if __name__ == "__main__":
    main()