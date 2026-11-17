#!/usr/bin/env python3
"""
Merge valuable records from historical Academy datasets into new KICD-aligned grade datasets.
This consolidates content so there's no confusion about which datasets to use.
"""

import hashlib
import json
import shutil
from pathlib import Path
from collections import defaultdict

ROOT = Path(__file__).resolve().parents[1]
KICD_BASE = ROOT / "datasets" / "curricula" / "english"
HISTORICAL_BASE = ROOT / "datasets" / "curricula" / "english"

CONSENT = "The project owner authorized original Mentra Academy educational content creation and KICD-aligned curriculum preparation on 2026-11-17. KICD curriculum designs are reference only; no copied passages."
SOURCE_BATCH = "kicd_merged_historical_v1.0.0"
FAMILY = "kicd_english_language"
VERSION = "1.0.0"
LANGUAGE = "en"
PROVENANCE = "original_synthetic_mentra_educational_text_2026-11-17_merged"

STRAND_TO_STAGE = {
    "listening_speaking": "sentences",
    "reading": "letters",
    "language_use": "sentences",
    "writing": "letters",
}

# Historical datasets to merge (with their KICD strand mapping)
HISTORICAL_DATASETS = {
    "pp1_pp2_foundational_literacy_v0.6.0": {
        "documents_file": "documents.jsonl",
        "strand_map": {
            "letters": "reading",
            "sentences": "listening_speaking",
            "stories": "reading",
        },
    },
    "g1_g3_contextual_reading_v0.7.0": {
        "documents_file": "documents.jsonl",
        "strand_map": {
            "stories": "reading",
            "paragraphs": "reading",
        },
    },
    "g1_g3_grounded_narrative_reading_v0.8.0": {
        "documents_file": "documents.jsonl",
        "strand_map": {
            "stories": "reading",
        },
    },
    "pp1_g3_mixed_english_source_v0.5.0": {
        "documents_file": "documents.jsonl",
        "strand_map": {
            "letters": "reading",
            "sentences": "listening_speaking",
            "stories": "reading",
            "paragraphs": "reading",
        },
    },
    "pp1_g3_cumulative_snapshot_v0.6.0_candidate": {
        "documents_file": "documents.jsonl",
        "strand_map": {
            "letters": "reading",
            "sentences": "listening_speaking",
            "stories": "reading",
            "paragraphs": "reading",
        },
    },
    # Skip the later snapshots (interaction, identity, selection, copying) as they're preregistered lesson candidates
    # not general curriculum content
}


def load_historical_records(dataset_name):
    """Load records from a historical dataset."""
    config = HISTORICAL_DATASETS[dataset_name]
    path = HISTORICAL_BASE / dataset_name / config["documents_file"]
    
    if not path.exists():
        print(f"  WARNING: {path} not found")
        return []
    
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return records


def map_to_kicd_strand(original_stage, strand_map):
    """Map Mentra stage to KICD strand."""
    return strand_map.get(original_stage, "reading")


def map_to_theme(level, text, original_theme=None):
    """Determine KICD theme based on content and level."""
    # Simple keyword-based theme mapping
    text_lower = text.lower()
    
    if level == "PP1":
        if any(w in text_lower for w in ["greet", "morning", "afternoon", "evening", "farewell", "goodbye"]):
            return "Greetings and Farewell"
        elif any(w in text_lower for w in ["name", "age", "myself", "body", "clothes"]):
            return "Myself"
        elif any(w in text_lower for w in ["family", "mother", "father", "sister", "brother"]):
            return "My Family"
        elif any(w in text_lower for w in ["home", "kitchen", "bedroom", "house", "room"]):
            return "My Home"
        elif any(w in text_lower for w in ["neighbour", "community", "doctor", "teacher", "postman"]):
            return "My Neighbourhood"
        elif any(w in text_lower for w in ["school", "class", "teacher", "book", "desk", "learn"]):
            return "My School"
        else:
            return "Myself"  # default
    
    elif level == "PP2":
        if any(w in text_lower for w in ["greet", "morning", "afternoon", "evening", "farewell"]):
            return "Greetings and Farewell"
        elif any(w in text_lower for w in ["neighbour", "community", "hospital", "shop", "market"]):
            return "Our Neighbourhood"
        elif any(w in text_lower for w in ["school", "class", "teacher", "compound", "building"]):
            return "Our School"
        elif any(w in text_lower for w in ["market", "buy", "sell", "price", "money"]):
            return "Our Market"
        elif any(w in text_lower for w in ["animal", "cow", "dog", "cat", "giraffe", "lion"]):
            return "Animals"
        elif any(w in text_lower for w in ["weather", "sunny", "rainy", "cloudy", "windy"]):
            return "Weather Conditions"
        elif any(w in text_lower for w in ["water", "tap", "river", "well", "drink"]):
            return "Water"
        elif any(w in text_lower for w in ["time", "day", "week", "monday", "routine", "clock"]):
            return "Time"
        elif any(w in text_lower for w in ["transport", "bus", "car", "train", "plane", "bicycle"]):
            return "Transport"
        else:
            return "Our Neighbourhood"  # default
    
    elif level in ["G1", "G2", "G3"]:
        if any(w in text_lower for w in ["greet", "hello", "morning", "afternoon"]):
            return "Greetings"
        elif any(w in text_lower for w in ["school", "class", "teacher", "learn", "book", "desk"]):
            return "School"
        elif any(w in text_lower for w in ["family", "mother", "father", "sister", "brother", "home"]):
            return "Family"
        elif any(w in text_lower for w in ["home", "house", "kitchen", "bedroom", "garden"]):
            return "Home"
        elif any(w in text_lower for w in ["time", "day", "week", "month", "year", "clock", "calendar"]):
            return "Time"
        elif any(w in text_lower for w in ["weather", "rain", "sun", "cloud", "wind", "environment", "plant", "tree"]):
            return "Weather and our Environment"
        elif any(w in text_lower for w in ["hygiene", "clean", "wash", "health", "teeth", "hand"]):
            return "Hygiene"
        elif any(w in text_lower for w in ["animal", "wild", "domestic", "farm", "pet"]):
            return "Animals"
        elif any(w in text_lower for w in ["market", "buy", "sell", "money", "shop"]):
            return "Market"
        elif any(w in text_lower for w in ["transport", "bus", "car", "train", "road", "travel"]):
            return "Transport"
        else:
            return "School"  # default
    
    return "School"


def create_kicd_record(hist_record, kicd_strand, theme, level, counter):
    """Create a KICD-format record from historical record."""
    text = hist_record.get("text", "")
    split = hist_record.get("split", "train")
    
    # Generate unique ID with counter to avoid collisions
    record_id = f"kicd-{level.lower()}-{theme.lower().replace(' ', '-')}-merged-{counter:04d}"
    sha256 = hashlib.sha256(text.encode("utf-8")).hexdigest()
    stage = STRAND_TO_STAGE[kicd_strand]
    
    lesson_key = f"{level.lower()}_{theme.lower().replace(' ', '_')}_merged_{counter:04d}"
    family_key = f"{FAMILY}:{lesson_key}"
    template_family_key = f"{FAMILY}:template:{lesson_key}"
    
    storage_base = f"datasets/curricula/english/kicd_{level.lower()}_english_language_activities_v1.0.0"
    storage_location = f"{storage_base}/{kicd_strand}/{theme.lower().replace(' ', '_')}_merged_{split}.jsonl"
    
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
        "sub_strand": "merged",
        "kicd_strand": kicd_strand,
        "original_dataset": hist_record.get("source_batch", "unknown"),
        "original_id": hist_record.get("id", "unknown"),
    }


def merge_historical():
    """Main merge function."""
    # Track records to add per KICD dataset
    kicd_additions = defaultdict(lambda: defaultdict(list))  # level -> strand -> records
    counter = 0
    
    for hist_name, config in HISTORICAL_DATASETS.items():
        print(f"\nProcessing {hist_name}...")
        records = load_historical_records(hist_name)
        print(f"  Loaded {len(records)} records")
        
        strand_map = config["strand_map"]
        kept = 0
        
        for rec in records:
            level = rec.get("educational_level", "").upper()
            if level not in ["PP1", "PP2", "G1", "G2", "G3"]:
                continue  # Skip records without proper level
            
            original_stage = rec.get("stage", "")
            kicd_strand = map_to_kicd_strand(original_stage, strand_map)
            theme = map_to_theme(level, rec.get("text", ""))
            
            kicd_rec = create_kicd_record(rec, kicd_strand, theme, level, counter)
            kicd_additions[level][kicd_strand].append(kicd_rec)
            kept += 1
            counter += 1
        
        print(f"  Kept {kept} records with valid levels")
    
    # Write additions to KICD datasets
    print("\n=== Writing additions to KICD datasets ===")
    for level, strands in kicd_additions.items():
        kicd_dir = KICD_BASE / f"kicd_{level.lower()}_english_language_activities_v1.0.0"
        
        for strand, records in strands.items():
            if not records:
                continue
            
            strand_dir = kicd_dir / strand
            strand_dir.mkdir(parents=True, exist_ok=True)
            
            # Separate train/dev
            train_recs = [r for r in records if r["split"] == "train"]
            dev_recs = [r for r in records if r["split"] == "development"]
            
            # Append to existing files
            train_file = strand_dir / "merged_train.jsonl"
            dev_file = strand_dir / "merged_development.jsonl"
            
            # Read existing to avoid duplicates (use normalized text for comparison)
            existing_norm_hashes = set()
            for f in [train_file, dev_file]:
                if f.exists():
                    with open(f, "r", encoding="utf-8") as fp:
                        for line in fp:
                            line = line.strip()
                            if line:
                                try:
                                    rec = json.loads(line)
                                    normalized = " ".join(rec["text"].casefold().split())
                                    existing_norm_hashes.add(hashlib.sha256(normalized.encode()).hexdigest())
                                except:
                                    pass
            
            # Also check existing KICD files in this strand directory
            for f in strand_dir.glob("*.jsonl"):
                if f.name not in ["merged_train.jsonl", "merged_development.jsonl"]:
                    with open(f, "r", encoding="utf-8") as fp:
                        for line in fp:
                            line = line.strip()
                            if line:
                                try:
                                    rec = json.loads(line)
                                    normalized = " ".join(rec["text"].casefold().split())
                                    existing_norm_hashes.add(hashlib.sha256(normalized.encode()).hexdigest())
                                except:
                                    pass
            
            # Write new train records
            new_train = 0
            with open(train_file, "a", encoding="utf-8") as f:
                for rec in train_recs:
                    normalized = " ".join(rec["text"].casefold().split())
                    norm_hash = hashlib.sha256(normalized.encode()).hexdigest()
                    if norm_hash not in existing_norm_hashes:
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        existing_norm_hashes.add(norm_hash)
                        new_train += 1
            
            # Write new dev records
            new_dev = 0
            if dev_recs:
                with open(dev_file, "a", encoding="utf-8") as f:
                    for rec in dev_recs:
                        normalized = " ".join(rec["text"].casefold().split())
                        norm_hash = hashlib.sha256(normalized.encode()).hexdigest()
                        if norm_hash not in existing_norm_hashes:
                            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                            existing_norm_hashes.add(norm_hash)
                            new_dev += 1
            
            print(f"  {level} {strand}: +{new_train} train, +{new_dev} dev")
    
    print("\nMerge complete!")


if __name__ == "__main__":
    merge_historical()