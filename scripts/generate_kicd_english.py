#!/usr/bin/env python3
"""
Generate KICD-aligned PP1/PP2 English Language Activities datasets.
Original Mentra-authored content aligned to KICD competency framework.
Matches Mentra V2 document schema (src/mentra/data/documents.py).
"""

import hashlib
import json
import os
from pathlib import Path
from datetime import datetime

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "datasets" / "curricula" / "english" / "kicd_pp1_pp2_language_activities_v1.0.0"

CONSENT = "The project owner authorized original Mentra Academy educational content creation and KICD-aligned curriculum preparation on 2026-11-17. KICD curriculum designs are reference only; no copied passages."
SOURCE_BATCH = "kicd_aligned_v1.0.0"
FAMILY = "kicd_pp1_pp2_language"
VERSION = "1.0.0"
LANGUAGE = "en"
PROVENANCE = "original_synthetic_mentra_educational_text_2026-11-17"
STORAGE_BASE = "datasets/curricula/english/kicd_pp1_pp2_language_activities_v1.0.0"

# KICD stages map to Mentra stages
# letters: letter recognition, phonics, print awareness
# sentences: oral language, simple sentences, comprehension
# stories: narrative, connected text
# paragraphs: extended text (not used in PP1/PP2)
STRAND_TO_STAGE = {
    "listening_speaking": "sentences",
    "reading": "letters",  # PP1/PP2 reading is pre-reading/letter recognition
    "writing": "letters",  # PP1/PP2 writing is letter formation
}

# PP1 Curriculum Structure
PP1_CURRICULUM = {
    "Greetings and Farewell": {
        "listening_speaking": [
            ("1.1.1", "Greetings and farewell", 3),
            ("1.1.2", "Time-related greetings and farewell", 3),
        ],
        "reading": [
            ("1.2.1", "Reading readiness", 4),
        ],
        "writing": [
            ("1.3.1", "Print awareness", 2),
        ],
    },
    "Myself": {
        "listening_speaking": [
            ("2.1.1", "Self awareness", 2),
            ("2.1.2", "Listening for enjoyment", 3),
        ],
        "reading": [
            ("2.2.1", "Book handling", 2),
            ("2.2.2", "Reading posture", 2),
        ],
        "writing": [
            ("3.3.1", "Scribbling and drawing", 3),
        ],
    },
    "My Family": {
        "listening_speaking": [
            ("3.1.1", "Family members", 2),
            ("3.1.2", "Talking about family", 2),
        ],
        "reading": [
            ("3.2.1", "Picture reading", 3),
        ],
        "writing": [
            ("3.3.1", "Scribbling and drawing family", 3),
        ],
    },
    "My Home": {
        "listening_speaking": [
            ("4.1.1", "Home vocabulary", 3),
            ("4.1.2", "Describing home activities", 2),
        ],
        "reading": [
            ("4.2.1", "Environmental print", 2),
        ],
        "writing": [
            ("4.3.1", "Pattern writing", 3),
        ],
    },
    "My Neighbourhood": {
        "listening_speaking": [
            ("5.1.1", "Neighbourhood sounds", 2),
            ("5.1.2", "Community helpers", 2),
        ],
        "reading": [
            ("5.2.1", "Sign reading", 2),
        ],
        "writing": [
            ("5.3.1", "Tracing shapes", 2),
        ],
    },
    "My School": {
        "listening_speaking": [
            ("6.1.1", "School routines", 3),
            ("6.1.2", "Classroom language", 2),
        ],
        "reading": [
            ("6.2.1", "Classroom labels", 2),
        ],
        "writing": [
            ("6.3.1", "Name writing", 3),
        ],
    },
}

# PP2 Curriculum Structure
PP2_CURRICULUM = {
    "Greetings and Farewell": {
        "listening_speaking": [
            ("1.1.1", "Greetings and farewell", 3),
            ("1.1.2", "Time-related greetings and farewell", 2),
        ],
        "reading": [
            ("1.2.1", "Reading readiness", 3),
        ],
        "writing": [
            ("1.3.1", "Writing readiness", 2),
        ],
    },
    "Our Neighbourhood": {
        "listening_speaking": [
            ("2.1.1", "Listening for comprehension", 2),
            ("2.1.2", "News telling", 2),
        ],
        "reading": [
            ("2.2.1", "Book handling", 2),
            ("2.2.2", "Reading readiness", 2),
            ("2.2.3", "Letter recognition", 8),
        ],
        "writing": [
            ("2.3.1", "Letter writing", 6),
            ("2.3.2", "Writing practice", 2),
        ],
    },
    "Our School": {
        "listening_speaking": [
            ("3.1.1", "Active Listening", 2),
            ("3.1.2", "Self-expression", 2),
        ],
        "reading": [
            ("3.2.1", "Print awareness", 3),
            ("3.2.2", "Reading syllables", 2),
        ],
        "writing": [
            ("3.3.1", "Drawing and colouring pictures", 1),
            ("3.3.2", "Writing syllables", 2),
        ],
    },
    "Our Market": {
        "listening_speaking": [
            ("4.1.1", "Polite language", 2),
            ("4.1.2", "Passing information", 2),
        ],
        "reading": [
            ("4.2.1", "Visual discrimination", 3),
            ("4.2.2", "Letter-sound correspondence", 4),
            ("4.2.3", "Reading syllables", 2),
        ],
        "writing": [
            ("4.3.1", "Eye-hand coordination", 2),
            ("4.3.2", "Writing letters of the alphabet", 2),
        ],
    },
    "Animals": {
        "listening_speaking": [
            ("5.1.1", "Animal sounds", 2),
            ("5.1.2", "Describing animals", 2),
        ],
        "reading": [
            ("5.2.1", "Animal names reading", 3),
        ],
        "writing": [
            ("5.3.1", "Writing animal names", 3),
        ],
    },
    "Weather Conditions": {
        "listening_speaking": [
            ("6.1.1", "Weather vocabulary", 2),
            ("6.1.2", "Weather descriptions", 2),
        ],
        "reading": [
            ("6.2.1", "Weather symbols reading", 2),
        ],
        "writing": [
            ("6.3.1", "Weather word writing", 2),
        ],
    },
    "Water": {
        "listening_speaking": [
            ("7.1.1", "Water sources", 2),
            ("7.1.2", "Water uses", 2),
        ],
        "reading": [
            ("7.2.1", "Water words reading", 2),
        ],
        "writing": [
            ("7.3.1", "Water word writing", 2),
        ],
    },
    "Time": {
        "listening_speaking": [
            ("8.1.1", "Daily routines", 2),
            ("8.1.2", "Days of the week", 2),
        ],
        "reading": [
            ("8.2.1", "Time words reading", 2),
        ],
        "writing": [
            ("8.3.1", "Time word writing", 2),
        ],
    },
    "Transport": {
        "listening_speaking": [
            ("9.1.1", "Transport modes", 2),
            ("9.1.2", "Transport sounds", 2),
        ],
        "reading": [
            ("9.2.1", "Transport words reading", 2),
        ],
        "writing": [
            ("9.3.1", "Transport word writing", 2),
        ],
    },
}

# Content templates for generating original examples
TEMPLATES = {
    "listening_speaking": {
        "Greetings and farewell": [
            "Teacher: Good morning, class. Students: Good morning, teacher.",
            "Teacher: How are you today? Student: I am fine, thank you.",
            "Teacher: Goodbye, children. Students: Goodbye, teacher.",
            "Teacher: Good afternoon. Student: Good afternoon, teacher.",
            "Teacher: Have a nice day. Student: Thank you, you too.",
        ],
        "Time-related greetings and farewell": [
            "Teacher: Good morning, it is 8 o'clock. Students: Good morning!",
            "Teacher: Good afternoon, the sun is high. Students: Good afternoon!",
            "Teacher: Good evening, the day is done. Students: Good evening!",
        ],
        "Self awareness": [
            "Teacher: What is your name? Student: My name is [Name].",
            "Teacher: How old are you? Student: I am [Age] years old.",
            "Teacher: Point to your nose. Student: (points to nose)",
        ],
        "Listening for enjoyment": [
            "Teacher reads a short rhyme. Student: claps along.",
            "Teacher sings a song. Student: hums the tune.",
            "Teacher tells a short story. Student: smiles and listens.",
        ],
        "Family members": [
            "Teacher: Who is this? Student: This is my mother/father/sister/brother.",
            "Teacher: How many people in your family? Student: There are [Number] of us.",
        ],
        "Talking about family": [
            "Teacher: What does your mother do? Student: She cooks/works/teaches.",
            "Teacher: Tell me about your brother. Student: He plays football.",
        ],
        "Home vocabulary": [
            "Teacher: What is this room? Student: This is the kitchen/bedroom/sitting room.",
            "Teacher: Where do you sleep? Student: I sleep in the bedroom.",
            "Teacher: What do you use to cook? Student: We use a stove/jiko.",
        ],
        "Describing home activities": [
            "Teacher: What do you do at home? Student: I help sweep/wash dishes/fetch water.",
            "Teacher: Who cooks at home? Student: My mother/father cooks.",
        ],
        "Neighbourhood sounds": [
            "Teacher plays sound of car. Student: That is a car.",
            "Teacher plays sound of bird. Student: That is a bird singing.",
            "Teacher plays sound of rain. Student: It is raining.",
        ],
        "Community helpers": [
            "Teacher: Who helps when we are sick? Student: The doctor/nurse.",
            "Teacher: Who teaches us? Student: The teacher.",
            "Teacher: Who brings letters? Student: The postman.",
        ],
        "School routines": [
            "Teacher: What do we do first in the morning? Student: We pray/sing.",
            "Teacher: When do we eat lunch? Student: At 1 o'clock.",
            "Teacher: How do we line up? Student: We stand in a straight line.",
        ],
        "Classroom language": [
            "Teacher: Please sit down. Student: (sits down)",
            "Teacher: Open your book. Student: (opens book)",
            "Teacher: Raise your hand. Student: (raises hand)",
        ],
        "Listening for comprehension": [
            "Teacher reads: 'The cat sat on the mat.' Question: Where did the cat sit? Student: On the mat.",
            "Teacher reads: 'Mary has a red ball.' Question: What color is the ball? Student: Red.",
        ],
        "News telling": [
            "Teacher: What did you do yesterday? Student: I played with my friend.",
            "Teacher: Tell us about your weekend. Student: I went to church/farm/shop.",
        ],
        "Active Listening": [
            "Teacher: Listen and do: Touch your head. Student: (touches head)",
            "Teacher: Listen and do: Clap three times. Student: (claps three times)",
        ],
        "Self-expression": [
            "Teacher: How do you feel today? Student: I feel happy/sad/excited.",
            "Teacher: What is your favorite color? Student: My favorite color is blue/red/green.",
        ],
        "Polite language": [
            "Teacher: How do you ask for something? Student: Please may I have...",
            "Teacher: What do you say when given? Student: Thank you.",
            "Teacher: What do you say when you bump someone? Student: Excuse me/sorry.",
        ],
        "Passing information": [
            "Teacher: Tell John the book is on the table. Student: John, the book is on the table.",
            "Teacher: Ask Mary to close the door. Student: Mary, please close the door.",
        ],
        "Animal sounds": [
            "Teacher: What sound does a cow make? Student: Moo.",
            "Teacher: What sound does a dog make? Student: Woof woof.",
            "Teacher: What sound does a cat make? Student: Meow.",
        ],
        "Describing animals": [
            "Teacher: What color is a zebra? Student: Black and white.",
            "Teacher: Which animal has a long neck? Student: A giraffe.",
            "Teacher: Which animal gives us milk? Student: A cow.",
        ],
        "Weather vocabulary": [
            "Teacher: How is the weather today? Student: It is sunny/cloudy/rainy/windy.",
            "Teacher: What do you see in the sky? Student: I see clouds/sun/rain.",
        ],
        "Weather descriptions": [
            "Teacher: What do you wear when it rains? Student: I wear a raincoat/boots.",
            "Teacher: What do you do when it is hot? Student: I drink water/sit in shade.",
        ],
        "Water sources": [
            "Teacher: Where do we get water? Student: From the tap/river/well/borehole.",
            "Teacher: What is the source of rain water? Student: The sky/clouds.",
        ],
        "Water uses": [
            "Teacher: What do we use water for? Student: Drinking/washing/cooking/cleaning.",
            "Teacher: Do plants need water? Student: Yes, plants need water to grow.",
        ],
        "Daily routines": [
            "Teacher: What time do you wake up? Student: I wake up at 6 o'clock.",
            "Teacher: What do you do before school? Student: I brush my teeth/eat breakfast.",
        ],
        "Days of the week": [
            "Teacher: What day is today? Student: Today is Monday/Tuesday/Wednesday...",
            "Teacher: How many days in a week? Student: Seven days.",
        ],
        "Transport modes": [
            "Teacher: How do you come to school? Student: I walk/come by bus/bicycle/car.",
            "Teacher: Which transport flies? Student: An aeroplane.",
            "Teacher: Which transport moves on rails? Student: A train.",
        ],
        "Transport sounds": [
            "Teacher plays car sound. Student: That is a car.",
            "Teacher plays train sound. Student: That is a train. Choo choo!",
            "Teacher plays aeroplane sound. Student: That is an aeroplane.",
        ],
    },
    "reading": {
        "Reading readiness": [
            "Teacher shows book cover. Student: Points to picture of [object].",
            "Teacher: Where is the title? Student: (points to title)",
            "Teacher: Turn the page. Student: (turns page carefully)",
            "Teacher: Show me the front of the book. Student: (shows front cover)",
        ],
        "Print awareness": [
            "Teacher: Find the letter A. Student: (points to A)",
            "Teacher: This word says 'cat'. Student: (looks at word)",
            "Teacher: Words go from left to right. Student: (traces left to right)",
        ],
        "Book handling": [
            "Teacher: Hold the book gently. Student: (holds book with two hands)",
            "Teacher: Turn pages one by one. Student: (turns pages carefully)",
            "Teacher: Put the book back on the shelf. Student: (places book upright)",
        ],
        "Reading posture": [
            "Teacher: Sit up straight. Student: (sits upright)",
            "Teacher: Hold book at eye level. Student: (raises book)",
            "Teacher: Keep both feet on floor. Student: (places feet down)",
        ],
        "Picture reading": [
            "Teacher shows family picture. Student: This is a family. Father, mother, children.",
            "Teacher shows home picture. Student: I see a house, tree, car.",
            "Teacher shows school picture. Student: Children are reading/playing.",
        ],
        "Environmental print": [
            "Teacher shows STOP sign. Student: This says stop.",
            "Teacher shows school name. Student: This is our school name.",
            "Teacher shows EXIT sign. Student: This says exit.",
        ],
        "Sign reading": [
            "Teacher shows hospital sign. Student: This is a hospital.",
            "Teacher shows market sign. Student: This is the market.",
            "Teacher shows school sign. Student: This is a school.",
        ],
        "Classroom labels": [
            "Teacher points to 'Door' label. Student: This says door.",
            "Teacher points to 'Window' label. Student: This says window.",
            "Teacher points to 'Desk' label. Student: This says desk.",
        ],
        "Letter recognition": [
            "Teacher shows letter A. Student: This is A. /a/ /a/ apple.",
            "Teacher shows letter B. Student: This is B. /b/ /b/ ball.",
            "Teacher shows letter C. Student: This is C. /c/ /c/ cat.",
            "Teacher shows letter D. Student: This is D. /d/ /d/ dog.",
            "Teacher shows letter E. Student: This is E. /e/ /e/ egg.",
            "Teacher shows letter F. Student: This is F. /f/ /f/ fish.",
            "Teacher shows letter G. Student: This is G. /g/ /g/ goat.",
            "Teacher shows letter H. Student: This is H. /h/ /h/ hat.",
        ],
        "Reading syllables": [
            "Teacher shows 'ba'. Student: /ba/ /ba/ ba.",
            "Teacher shows 'bu'. Student: /bu/ /bu/ bu.",
            "Teacher shows 'da'. Student: /da/ /da/ da.",
            "Teacher shows 'du'. Student: /du/ /du/ du.",
            "Teacher shows 'ma'. Student: /ma/ /ma/ ma.",
            "Teacher shows 'mu'. Student: /mu/ /mu/ mu.",
        ],
        "Visual discrimination": [
            "Teacher shows b and d. Student: This is b, this is d. They are different.",
            "Teacher shows p and q. Student: This is p, this is q. They are different.",
            "Teacher shows m and n. Student: This is m, this is n. They are different.",
        ],
        "Letter-sound correspondence": [
            "Teacher says /s/. Student points to S.",
            "Teacher says /t/. Student points to T.",
            "Teacher says /m/. Student points to M.",
            "Teacher says /n/. Student points to N.",
        ],
        "Animal names reading": [
            "Teacher shows 'cat'. Student reads: cat.",
            "Teacher shows 'dog'. Student reads: dog.",
            "Teacher shows 'cow'. Student reads: cow.",
        ],
        "Weather symbols reading": [
            "Teacher shows sun symbol. Student: Sunny.",
            "Teacher shows cloud symbol. Student: Cloudy.",
            "Teacher shows rain drops. Student: Rainy.",
        ],
        "Water words reading": [
            "Teacher shows 'tap'. Student reads: tap.",
            "Teacher shows 'well'. Student reads: well.",
            "Teacher shows 'river'. Student reads: river.",
        ],
        "Time words reading": [
            "Teacher shows 'morning'. Student reads: morning.",
            "Teacher shows 'evening'. Student reads: evening.",
            "Teacher shows 'Monday'. Student reads: Monday.",
        ],
        "Transport words reading": [
            "Teacher shows 'bus'. Student reads: bus.",
            "Teacher shows 'car'. Student reads: car.",
            "Teacher shows 'bike'. Student reads: bike.",
        ],
    },
    "writing": {
        "Print awareness": [
            "Teacher: Trace the letter A. Student: (traces A with finger)",
            "Teacher: Draw a circle. Student: (draws circle)",
            "Teacher: Make lines top to bottom. Student: (draws vertical lines)",
        ],
        "Scribbling and drawing": [
            "Teacher: Draw your family. Student: (draws stick figures)",
            "Teacher: Draw your house. Student: (draws house with roof)",
            "Teacher: Scribble freely. Student: (makes marks on paper)",
        ],
        "Scribbling and drawing family": [
            "Teacher: Draw your family. Student: (draws stick figures)",
            "Teacher: Draw your family members. Student: (draws mother, father, siblings)",
            "Teacher: Colour your family picture. Student: (colours the drawing)",
        ],
        "Pattern writing": [
            "Teacher: Draw zigzag lines. Student: (draws zigzags)",
            "Teacher: Draw wave lines. Student: (draws waves)",
            "Teacher: Draw loops. Student: (draws loops)",
        ],
        "Tracing shapes": [
            "Teacher: Trace the circle. Student: (traces circle)",
            "Teacher: Trace the square. Student: (traces square)",
            "Teacher: Trace the triangle. Student: (traces triangle)",
        ],
        "Name writing": [
            "Teacher: Write your name. Student: (writes first name)",
            "Teacher: Trace your name. Student: (traces name card)",
            "Teacher: Write the first letter of your name. Student: (writes initial)",
        ],
        "Writing readiness": [
            "Teacher: Hold pencil correctly. Student: (uses tripod grip)",
            "Teacher: Draw lines left to right. Student: (draws horizontal lines)",
            "Teacher: Colour inside the shape. Student: (colours inside lines)",
        ],
        "Letter writing": [
            "Teacher: Write letter A. Student: (writes A)",
            "Teacher: Write letter B. Student: (writes B)",
            "Teacher: Write letter C. Student: (writes C)",
            "Teacher: Write letter D. Student: (writes D)",
            "Teacher: Write letter E. Student: (writes E)",
            "Teacher: Write letter F. Student: (writes F)",
        ],
        "Writing practice": [
            "Teacher: Write your name again. Student: (writes name)",
            "Teacher: Write letters A to F. Student: (writes A B C D E F)",
            "Teacher: Copy the word 'cat'. Student: (writes cat)",
        ],
        "Drawing and colouring pictures": [
            "Teacher: Draw and colour a ball. Student: (draws circle, colours it)",
            "Teacher: Draw and colour a tree. Student: (draws tree, colours green/brown)",
        ],
        "Writing syllables": [
            "Teacher: Write 'ba'. Student: (writes ba)",
            "Teacher: Write 'bu'. Student: (writes bu)",
            "Teacher: Write 'da'. Student: (writes da)",
            "Teacher: Write 'du'. Student: (writes du)",
        ],
        "Eye-hand coordination": [
            "Teacher: Trace the dotted line. Student: (traces carefully)",
            "Teacher: Connect the dots. Student: (connects dots)",
            "Teacher: Cut along the line. Student: (cuts with scissors)",
        ],
        "Writing letters of the alphabet": [
            "Teacher: Write G. Student: (writes G)",
            "Teacher: Write H. Student: (writes H)",
            "Teacher: Write I. Student: (writes I)",
            "Teacher: Write J. Student: (writes J)",
        ],
        "Writing animal names": [
            "Teacher: Write 'cat'. Student: (writes cat)",
            "Teacher: Write 'dog'. Student: (writes dog)",
            "Teacher: Write 'cow'. Student: (writes cow)",
        ],
        "Weather word writing": [
            "Teacher: Write 'sun'. Student: (writes sun)",
            "Teacher: Write 'rain'. Student: (writes rain)",
            "Teacher: Write 'wind'. Student: (writes wind)",
        ],
        "Water word writing": [
            "Teacher: Write 'water'. Student: (writes water)",
            "Teacher: Write 'tap'. Student: (writes tap)",
            "Teacher: Write 'cup'. Student: (writes cup)",
        ],
        "Time word writing": [
            "Teacher: Write 'day'. Student: (writes day)",
            "Teacher: Write 'night'. Student: (writes night)",
            "Teacher: Write 'week'. Student: (writes week)",
        ],
        "Transport word writing": [
            "Teacher: Write 'bus'. Student: (writes bus)",
            "Teacher: Write 'car'. Student: (writes car)",
            "Teacher: Write 'van'. Student: (writes van)",
        ],
    },
}


def make_record(text, split, level, theme, sub_strand_code, strand, template_family, lesson_num):
    """Create a document record matching Mentra V2 schema."""
    record_id = f"kicd-{level.lower()}-{theme.lower().replace(' ', '-')}-{sub_strand_code.replace('.', '-')}-{lesson_num:03d}"
    sha256 = hashlib.sha256(text.encode("utf-8")).hexdigest()
    stage = STRAND_TO_STAGE[strand]
    
    # Family and template_family must be unique per lesson to avoid split leakage
    # Format matches existing academy: "pilot:S0-01", "pilot:template:S0-01"
    # Include level to avoid PP1/PP2 collisions
    lesson_key = f"{level.lower()}_{theme.lower().replace(' ', '_')}_{sub_strand_code.replace('.', '_')}_L{lesson_num:03d}"
    family_key = f"{FAMILY}:{lesson_key}"
    template_family_key = f"{FAMILY}:template:{lesson_key}"
    
    storage_location = f"{STORAGE_BASE}/{level.lower()}/{strand}/{theme.lower().replace(' ', '_')}_{sub_strand_code.replace('.', '_')}_{split}.jsonl"
    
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


def write_jsonl(records, filepath):
    """Write records to JSONL file."""
    filepath.parent.mkdir(parents=True, exist_ok=True)
    with open(filepath, "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def write_metadata(filepath, level, theme, sub_strand_code, sub_strand_name, strand, lesson_count):
    """Write metadata JSON for a sub-strand."""
    meta = {
        "level": level,
        "theme": theme,
        "sub_strand_code": sub_strand_code,
        "sub_strand_name": sub_strand_name,
        "strand": strand,
        "mentra_stage": STRAND_TO_STAGE[strand],
        "lesson_count": lesson_count,
        "source": "KICD Pre-Primary Language Activities Curriculum Design",
        "created": datetime.now().isoformat(),
        "status": "staged_for_review",
    }
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)


def generate_level(curriculum, level):
    """Generate all datasets for a level (PP1 or PP2)."""
    for theme, strands in curriculum.items():
        for strand, sub_strands in strands.items():
            for sub_strand_code, sub_strand_name, lesson_count in sub_strands:
                templates = TEMPLATES.get(strand, {}).get(sub_strand_name, [])
                if not templates:
                    templates = TEMPLATES.get(strand, {}).get(theme, [])
                
                if not templates:
                    print(f"WARNING: No templates for {level} {theme} {strand} {sub_strand_name}")
                    continue
                
                train_records = []
                dev_records = []
                
                for i in range(lesson_count):
                    template = templates[i % len(templates)]
                    text = f"{template} [Lesson {i+1} of {lesson_count}] [Theme: {theme}] [Sub-strand: {sub_strand_code}] [Level: {level}]"
                    
                    # Smart split: if >=4 lessons, 25% dev; if 2-3 lessons, 1 dev; if 1 lesson, all train
                    if lesson_count >= 4:
                        split = "development" if (i % 4 == 3) else "train"
                    elif lesson_count >= 2:
                        split = "development" if (i == lesson_count - 1) else "train"
                    else:
                        split = "train"
                    
                    record = make_record(
                        text, split, level, theme, sub_strand_code, strand, sub_strand_name, i+1
                    )
                    if split == "train":
                        train_records.append(record)
                    else:
                        dev_records.append(record)
                
                strand_dir = OUT_DIR / level.lower() / strand
                base_name = f"{theme.lower().replace(' ', '_')}_{sub_strand_code.replace('.', '_')}"
                
                write_jsonl(train_records, strand_dir / f"{base_name}_train.jsonl")
                if dev_records:
                    write_jsonl(dev_records, strand_dir / f"{base_name}_development.jsonl")
                write_metadata(strand_dir / f"{base_name}_metadata.json", level, theme, sub_strand_code, sub_strand_name, strand, lesson_count)
                
                print(f"Generated {level} {theme} {strand} {sub_strand_name}: {len(train_records)} train, {len(dev_records)} dev")


def main():
    print("Generating PP1 datasets...")
    generate_level(PP1_CURRICULUM, "PP1")
    
    print("\nGenerating PP2 datasets...")
    generate_level(PP2_CURRICULUM, "PP2")
    
    print("\nDone!")


if __name__ == "__main__":
    main()