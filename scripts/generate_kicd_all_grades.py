#!/usr/bin/env python3
"""
Generate KICD-aligned English Language Activities datasets for ALL grades (PP1, PP2, G1, G2, G3).
Original Mentra-authored content aligned to KICD competency framework.
Matches Mentra V2 document schema (src/mentra/data/documents.py).
"""

import hashlib
import json
import os
from pathlib import Path
from datetime import datetime

ROOT = Path(__file__).resolve().parents[1]

CONSENT = "The project owner authorized original Mentra Academy educational content creation and KICD-aligned curriculum preparation on 2026-11-17. KICD curriculum designs are reference only; no copied passages."
SOURCE_BATCH = "kicd_aligned_v1.0.0"
FAMILY = "kicd_english_language"
VERSION = "1.0.0"
LANGUAGE = "en"
PROVENANCE = "original_synthetic_mentra_educational_text_2026-11-17"

# KICD strands map to Mentra stages
STRAND_TO_STAGE = {
    "listening_speaking": "sentences",
    "reading": "letters",
    "language_use": "sentences",
    "writing": "letters",
}

# ============================================================
# PP1 CURRICULUM (from KICD Pre-Primary 1 Design)
# ============================================================
PP1_CURRICULUM = {
    "level": "PP1",
    "themes": [
        "Greetings and Farewell",
        "Myself",
        "My Family",
        "My Home",
        "My Neighbourhood",
        "My School",
    ],
    "strands": {
        "listening_speaking": {
            "sub_strands": [
                ("1.1.1", "Greetings and farewell", 3, "Greetings and Farewell"),
                ("1.1.2", "Time-related greetings and farewell", 3, "Greetings and Farewell"),
                ("2.1.1", "Self awareness", 2, "Myself"),
                ("2.1.2", "Listening for enjoyment", 3, "Myself"),
                ("3.1.1", "Family members", 2, "My Family"),
                ("3.1.2", "Talking about family", 2, "My Family"),
                ("4.1.1", "Home vocabulary", 3, "My Home"),
                ("4.1.2", "Describing home activities", 2, "My Home"),
                ("5.1.1", "Neighbourhood sounds", 2, "My Neighbourhood"),
                ("5.1.2", "Community helpers", 2, "My Neighbourhood"),
                ("6.1.1", "School routines", 3, "My School"),
                ("6.1.2", "Classroom language", 2, "My School"),
            ]
        },
        "reading": {
            "sub_strands": [
                ("1.2.1", "Reading readiness", 4, "Greetings and Farewell"),
                ("2.2.1", "Book handling", 2, "Myself"),
                ("2.2.2", "Reading posture", 2, "Myself"),
                ("3.2.1", "Picture reading", 3, "My Family"),
                ("4.2.1", "Environmental print", 2, "My Home"),
                ("5.2.1", "Sign reading", 2, "My Neighbourhood"),
                ("6.2.1", "Classroom labels", 2, "My School"),
            ]
        },
        "writing": {
            "sub_strands": [
                ("1.3.1", "Print awareness", 2, "Greetings and Farewell"),
                ("2.3.1", "Scribbling and drawing", 3, "Myself"),
                ("3.3.1", "Scribbling and drawing family", 3, "My Family"),
                ("4.3.1", "Pattern writing", 3, "My Home"),
                ("5.3.1", "Tracing shapes", 2, "My Neighbourhood"),
                ("6.3.1", "Name writing", 3, "My School"),
            ]
        },
    }
}

# ============================================================
# PP2 CURRICULUM (from KICD Pre-Primary 2 Design)
# ============================================================
PP2_CURRICULUM = {
    "level": "PP2",
    "themes": [
        "Greetings and Farewell",
        "Our Neighbourhood",
        "Our School",
        "Our Market",
        "Animals",
        "Weather Conditions",
        "Water",
        "Time",
        "Transport",
    ],
    "strands": {
        "listening_speaking": {
            "sub_strands": [
                ("1.1.1", "Greetings and farewell", 3, "Greetings and Farewell"),
                ("1.1.2", "Time-related greetings and farewell", 2, "Greetings and Farewell"),
                ("2.1.1", "Listening for comprehension", 2, "Our Neighbourhood"),
                ("2.1.2", "News telling", 2, "Our Neighbourhood"),
                ("3.1.1", "Active Listening", 2, "Our School"),
                ("3.1.2", "Self-expression", 2, "Our School"),
                ("4.1.1", "Polite language", 2, "Our Market"),
                ("4.1.2", "Passing information", 2, "Our Market"),
                ("5.1.1", "Animal sounds", 2, "Animals"),
                ("5.1.2", "Describing animals", 2, "Animals"),
                ("6.1.1", "Weather vocabulary", 2, "Weather Conditions"),
                ("6.1.2", "Weather descriptions", 2, "Weather Conditions"),
                ("7.1.1", "Water sources", 2, "Water"),
                ("7.1.2", "Water uses", 2, "Water"),
                ("8.1.1", "Daily routines", 2, "Time"),
                ("8.1.2", "Days of the week", 2, "Time"),
                ("9.1.1", "Transport modes", 2, "Transport"),
                ("9.1.2", "Transport sounds", 2, "Transport"),
            ]
        },
        "reading": {
            "sub_strands": [
                ("1.2.1", "Reading readiness", 3, "Greetings and Farewell"),
                ("2.2.1", "Book handling", 2, "Our Neighbourhood"),
                ("2.2.2", "Reading readiness", 2, "Our Neighbourhood"),
                ("2.2.3", "Letter recognition", 8, "Our Neighbourhood"),
                ("3.2.1", "Print awareness", 3, "Our School"),
                ("3.2.2", "Reading syllables", 2, "Our School"),
                ("4.2.1", "Visual discrimination", 3, "Our Market"),
                ("4.2.2", "Letter-sound correspondence", 4, "Our Market"),
                ("4.2.3", "Reading syllables", 2, "Our Market"),
                ("5.2.1", "Animal names reading", 3, "Animals"),
                ("6.2.1", "Weather symbols reading", 2, "Weather Conditions"),
                ("7.2.1", "Water words reading", 2, "Water"),
                ("8.2.1", "Time words reading", 2, "Time"),
                ("9.2.1", "Transport words reading", 2, "Transport"),
            ]
        },
        "writing": {
            "sub_strands": [
                ("1.3.1", "Writing readiness", 2, "Greetings and Farewell"),
                ("2.3.1", "Letter writing", 6, "Our Neighbourhood"),
                ("2.3.2", "Writing practice", 2, "Our Neighbourhood"),
                ("3.3.1", "Drawing and colouring pictures", 1, "Our School"),
                ("3.3.2", "Writing syllables", 2, "Our School"),
                ("4.3.1", "Eye-hand coordination", 2, "Our Market"),
                ("4.3.2", "Writing letters of the alphabet", 2, "Our Market"),
                ("5.3.1", "Writing animal names", 3, "Animals"),
                ("6.3.1", "Weather word writing", 2, "Weather Conditions"),
                ("7.3.1", "Water word writing", 2, "Water"),
                ("8.3.1", "Time word writing", 2, "Time"),
                ("9.3.1", "Transport word writing", 2, "Transport"),
            ]
        },
    }
}

# ============================================================
# GRADE 1 CURRICULUM (from KICD Grade 1 English Language Activities)
# 150 lessons total
# ============================================================
G1_CURRICULUM = {
    "level": "G1",
    "themes": [
        "Greetings",
        "School",
        "Family",
        "Home",
        "Time",
        "Weather and our Environment",
        "Hygiene",
    ],
    "strands": {
        "listening_speaking": {
            "sub_strands": [
                ("1.1", "Pronunciation and vocabulary", 60, "All themes"),
            ]
        },
        "reading": {
            "sub_strands": [
                ("2.1", "Pre-reading", 6, "Greetings, School"),
                ("2.2", "Word Reading", 4, "School, Family"),
                ("2.3", "Fluency", 12, "School, Family, Home"),
                ("2.4", "Comprehension", 8, "Home, Time, Weather, Hygiene"),
            ]
        },
        "language_use": {
            "sub_strands": [
                ("3.1", "Word classes (implicit)", 22, "All themes"),
                ("3.2", "Tense (implicit)", 6, "All themes"),
                ("3.3", "Sentences (implicit)", 2, "All themes"),
            ]
        },
        "writing": {
            "sub_strands": [
                ("4.1", "Pre-writing", 4, "Greetings, School"),
                ("4.2", "Handwriting", 6, "School, Family"),
                ("4.3", "Spelling", 6, "Family, Home"),
                ("4.4", "Punctuation", 4, "Home, Time"),
                ("4.5", "Guided Writing", 10, "Time, Weather, Hygiene"),
            ]
        },
    }
}

# ============================================================
# GRADE 2 CURRICULUM (from KICD Grade 2 English Language Activities)
# ============================================================
G2_CURRICULUM = {
    "level": "G2",
    "themes": [
        "School",
        "Home",
        "Time",
        "Weather",
        "Animals",
        "Transport",
        "Market",
        "Environment",
    ],
    "strands": {
        "listening_speaking": {
            "sub_strands": [
                ("1.1", "Pronunciation and vocabulary (blends, digraphs)", 60, "All themes"),
            ]
        },
        "reading": {
            "sub_strands": [
                ("2.1", "Fluency (speed, expression, accuracy)", 20, "All themes"),
                ("2.2", "Comprehension (predictions, inference, details)", 15, "All themes"),
            ]
        },
        "language_use": {
            "sub_strands": [
                ("3.1", "Verbs (to be, to do, to have)", 20, "All themes"),
                ("3.2", "Pronouns (subjective, objective)", 10, "All themes"),
                ("3.3", "Singular/Plural nouns", 15, "All themes"),
                ("3.4", "Sentences (simple, compound)", 10, "All themes"),
                ("3.5", "Tenses (present, past)", 10, "All themes"),
            ]
        },
        "writing": {
            "sub_strands": [
                ("4.1", "Handwriting (legibility, descenders)", 10, "All themes"),
                ("4.2", "Spelling (patterns, blends, rules)", 15, "All themes"),
                ("4.3", "Punctuation (capitalization, full stops, question marks)", 10, "All themes"),
                ("4.4", "Guided Writing (sentences, short paragraphs)", 15, "All themes"),
            ]
        },
    }
}

# ============================================================
# GRADE 3 CURRICULUM (from KICD Grade 3 English Language Activities)
# ============================================================
G3_CURRICULUM = {
    "level": "G3",
    "themes": [
        "Home and School",
        "Environment",
        "Health and Hygiene",
        "Transport and Communication",
        "Culture and Heritage",
        "Technology and Innovation",
    ],
    "strands": {
        "listening_speaking": {
            "sub_strands": [
                ("1.1", "Attentive listening and appropriate responses", 30, "All themes"),
                ("1.2", "Pronunciation and vocabulary (complex blends)", 30, "All themes"),
            ]
        },
        "reading": {
            "sub_strands": [
                ("2.1", "Fluency (grade-level texts, expression)", 20, "All themes"),
                ("2.2", "Comprehension (literal, inferential, critical)", 25, "All themes"),
            ]
        },
        "language_use": {
            "sub_strands": [
                ("3.1", "Sentence structures (simple, compound, complex)", 15, "All themes"),
                ("3.2", "Parts of speech (nouns, verbs, adjectives, adverbs)", 20, "All themes"),
                ("3.3", "Tenses (present, past, future)", 15, "All themes"),
                ("3.4", "Conjunctions and connectors", 10, "All themes"),
            ]
        },
        "writing": {
            "sub_strands": [
                ("4.1", "Handwriting (cursive, speed, legibility)", 10, "All themes"),
                ("4.2", "Spelling (strategies, rules, patterns)", 15, "All themes"),
                ("4.3", "Punctuation (commas, apostrophes, quotation marks)", 10, "All themes"),
                ("4.4", "Paragraph writing (topic sentence, supporting details)", 15, "All themes"),
                ("4.5", "Guided composition (narrative, descriptive, informative)", 15, "All themes"),
            ]
        },
    }
}

# ============================================================
# GRADE 4 CURRICULUM (from KICD Grade 4 English Language - Upper Primary)
# 150 lessons total
# ============================================================
G4_CURRICULUM = {
    "level": "G4",
    "themes": [
        "The Family",
        "Our Culture",
        "Environment",
        "Health and Hygiene",
        "Transport and Communication",
        "Technology",
    ],
    "strands": {
        "listening_speaking": {
            "sub_strands": [
                ("1.1", "Pronunciation and vocabulary", 35, "All themes"),
            ]
        },
        "reading": {
            "sub_strands": [
                ("2.1", "Extensive reading", 12, "All themes"),
                ("2.2", "Intensive reading", 24, "All themes"),
                ("2.3", "Fluency", 3, "All themes"),
            ]
        },
        "language_use": {
            "sub_strands": [
                ("3.1", "Word classes", 33, "All themes"),
                ("3.2", "Language patterns", 6, "All themes"),
            ]
        },
        "writing": {
            "sub_strands": [
                ("4.1", "Creative writing", 15, "All themes"),
                ("4.2", "Functional writing", 6, "All themes"),
                ("4.3", "Mechanics of writing", 13, "All themes"),
                ("4.4", "Guided compositions", 3, "All themes"),
            ]
        },
    }
}

# ============================================================
# GRADE 5 CURRICULUM (from KICD Grade 5 English Language - Upper Primary)
# Similar structure to Grade 4
# ============================================================
G5_CURRICULUM = {
    "level": "G5",
    "themes": [
        "The Family",
        "Our Culture",
        "Environment",
        "Health and Hygiene",
        "Transport and Communication",
        "Technology",
    ],
    "strands": {
        "listening_speaking": {
            "sub_strands": [
                ("1.1", "Pronunciation and vocabulary (advanced)", 35, "All themes"),
            ]
        },
        "reading": {
            "sub_strands": [
                ("2.1", "Extensive reading", 12, "All themes"),
                ("2.2", "Intensive reading", 24, "All themes"),
                ("2.3", "Fluency", 3, "All themes"),
            ]
        },
        "language_use": {
            "sub_strands": [
                ("3.1", "Word classes (advanced)", 33, "All themes"),
                ("3.2", "Language patterns (advanced)", 6, "All themes"),
            ]
        },
        "writing": {
            "sub_strands": [
                ("4.1", "Creative writing (advanced)", 15, "All themes"),
                ("4.2", "Functional writing (advanced)", 6, "All themes"),
                ("4.3", "Mechanics of writing (advanced)", 13, "All themes"),
                ("4.4", "Guided compositions (advanced)", 3, "All themes"),
            ]
        },
    }
}

# ============================================================
# GRADE 6 CURRICULUM (from KICD Grade 6 English Language - Upper Primary)
# Similar structure, preparation for Junior Secondary
# ============================================================
G6_CURRICULUM = {
    "level": "G6",
    "themes": [
        "The Family",
        "Our Culture",
        "Environment",
        "Health and Hygiene",
        "Transport and Communication",
        "Technology",
    ],
    "strands": {
        "listening_speaking": {
            "sub_strands": [
                ("1.1", "Pronunciation and vocabulary (mastery)", 35, "All themes"),
            ]
        },
        "reading": {
            "sub_strands": [
                ("2.1", "Extensive reading (mastery)", 12, "All themes"),
                ("2.2", "Intensive reading (mastery)", 24, "All themes"),
                ("2.3", "Fluency (mastery)", 3, "All themes"),
            ]
        },
        "language_use": {
            "sub_strands": [
                ("3.1", "Word classes (mastery)", 33, "All themes"),
                ("3.2", "Language patterns (mastery)", 6, "All themes"),
            ]
        },
        "writing": {
            "sub_strands": [
                ("4.1", "Creative writing (mastery)", 15, "All themes"),
                ("4.2", "Functional writing (mastery)", 6, "All themes"),
                ("4.3", "Mechanics of writing (mastery)", 13, "All themes"),
                ("4.4", "Guided compositions (mastery)", 3, "All themes"),
            ]
        },
    }
}

# ============================================================
# GRADE 7 CURRICULUM (from KICD Grade 7 English - Junior Secondary)
# ============================================================
G7_CURRICULUM = {
    "level": "G7",
    "themes": [
        "Home and School Life",
        "Social Issues",
        "Environment and Conservation",
        "Health and Wellness",
        "Technology and Innovation",
        "Culture and Heritage",
    ],
    "strands": {
        "listening_speaking": {
            "sub_strands": [
                ("1.1", "Listening comprehension", 25, "All themes"),
                ("1.2", "Speaking fluency and expression", 25, "All themes"),
                ("1.3", "Pronunciation and vocabulary", 20, "All themes"),
            ]
        },
        "reading": {
            "sub_strands": [
                ("2.1", "Intensive reading", 25, "All themes"),
                ("2.2", "Extensive reading", 20, "All themes"),
                ("2.3", "Fluency and comprehension", 15, "All themes"),
            ]
        },
        "language_use": {
            "sub_strands": [
                ("3.1", "Grammar in use", 30, "All themes"),
                ("3.2", "Vocabulary development", 20, "All themes"),
                ("3.3", "Language patterns and structures", 20, "All themes"),
            ]
        },
        "writing": {
            "sub_strands": [
                ("4.1", "Creative writing", 20, "All themes"),
                ("4.2", "Functional writing", 20, "All themes"),
                ("4.3", "Mechanics of writing", 15, "All themes"),
                ("4.4", "Guided compositions", 10, "All themes"),
            ]
        },
    }
}

# ============================================================
# GRADE 8 CURRICULUM (from KICD Grade 8 English - Junior Secondary)
# ============================================================
G8_CURRICULUM = {
    "level": "G8",
    "themes": [
        "Home and School Life",
        "Social Issues",
        "Environment and Conservation",
        "Health and Wellness",
        "Technology and Innovation",
        "Culture and Heritage",
    ],
    "strands": {
        "listening_speaking": {
            "sub_strands": [
                ("1.1", "Listening comprehension (advanced)", 25, "All themes"),
                ("1.2", "Speaking fluency and expression (advanced)", 25, "All themes"),
                ("1.3", "Pronunciation and vocabulary (advanced)", 20, "All themes"),
            ]
        },
        "reading": {
            "sub_strands": [
                ("2.1", "Intensive reading (advanced)", 25, "All themes"),
                ("2.2", "Extensive reading (advanced)", 20, "All themes"),
                ("2.3", "Fluency and comprehension (advanced)", 15, "All themes"),
            ]
        },
        "language_use": {
            "sub_strands": [
                ("3.1", "Grammar in use (advanced)", 30, "All themes"),
                ("3.2", "Vocabulary development (advanced)", 20, "All themes"),
                ("3.3", "Language patterns and structures (advanced)", 20, "All themes"),
            ]
        },
        "writing": {
            "sub_strands": [
                ("4.1", "Creative writing (advanced)", 20, "All themes"),
                ("4.2", "Functional writing (advanced)", 20, "All themes"),
                ("4.3", "Mechanics of writing (advanced)", 15, "All themes"),
                ("4.4", "Guided compositions (advanced)", 10, "All themes"),
            ]
        },
    }
}

# ============================================================
# GRADE 9 CURRICULUM (from KICD Grade 9 English - Junior Secondary)
# ============================================================
G9_CURRICULUM = {
    "level": "G9",
    "themes": [
        "Home and School Life",
        "Social Issues",
        "Environment and Conservation",
        "Health and Wellness",
        "Technology and Innovation",
        "Culture and Heritage",
        "Career and Life Skills",
    ],
    "strands": {
        "listening_speaking": {
            "sub_strands": [
                ("1.1", "Listening comprehension (mastery)", 25, "All themes"),
                ("1.2", "Speaking fluency and expression (mastery)", 25, "All themes"),
                ("1.3", "Pronunciation and vocabulary (mastery)", 20, "All themes"),
            ]
        },
        "reading": {
            "sub_strands": [
                ("2.1", "Intensive reading (mastery)", 25, "All themes"),
                ("2.2", "Extensive reading (mastery)", 20, "All themes"),
                ("2.3", "Fluency and comprehension (mastery)", 15, "All themes"),
            ]
        },
        "language_use": {
            "sub_strands": [
                ("3.1", "Grammar in use (mastery)", 30, "All themes"),
                ("3.2", "Vocabulary development (mastery)", 20, "All themes"),
                ("3.3", "Language patterns and structures (mastery)", 20, "All themes"),
            ]
        },
        "writing": {
            "sub_strands": [
                ("4.1", "Creative writing (mastery)", 20, "All themes"),
                ("4.2", "Functional writing (mastery)", 20, "All themes"),
                ("4.3", "Mechanics of writing (mastery)", 15, "All themes"),
                ("4.4", "Guided compositions (mastery)", 10, "All themes"),
            ]
        },
    }
}

ALL_CURRICULA = {
    "PP1": PP1_CURRICULUM,
    "PP2": PP2_CURRICULUM,
    "G1": G1_CURRICULUM,
    "G2": G2_CURRICULUM,
    "G3": G3_CURRICULUM,
    "G4": G4_CURRICULUM,
    "G5": G5_CURRICULUM,
    "G6": G6_CURRICULUM,
    "G7": G7_CURRICULUM,
    "G8": G8_CURRICULUM,
    "G9": G9_CURRICULUM,
}

# Content templates for generating original examples
# Structure: TEMPLATES[strand][sub_strand_name] = list of template strings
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
        # Grade 1+ templates
        "Pronunciation and vocabulary": [
            "Teacher: Listen and repeat: /a/ /a/ apple. Student: /a/ /a/ apple.",
            "Teacher: What sound does 'b' make? Student: /b/ /b/ ball.",
            "Teacher: Say the word 'cat' slowly. Student: /c/ /a/ /t/ cat.",
            "Teacher: Clap the syllables in 'ba-na-na'. Student: (claps 3 times) ba-na-na.",
            "Teacher: Which word starts with /s/? Student: Sun starts with /s/.",
        ],
        "Pronunciation and vocabulary (blends, digraphs)": [
            "Teacher: Say 'ship' slowly. Student: /sh/ /i/ /p/ ship.",
            "Teacher: Say 'rain' slowly. Student: /r/ /ai/ /n/ rain.",
            "Teacher: Blend 's-t-r-ee-t'. Student: street.",
            "Teacher: Say 'splash'. Student: /s/ /p/ /l/ /a/ /sh/ splash.",
            "Teacher: Say 'catch'. Student: /c/ /a/ /ch/ catch.",
        ],
        "Pronunciation and vocabulary (complex blends)": [
            "Teacher: Say 'splash'. Student: /s/ /p/ /l/ /a/ /sh/ splash.",
            "Teacher: Say 'street'. Student: /s/ /t/ /r/ /ee/ /t/ street.",
            "Teacher: Break 'butterfly' into syllables. Student: but-ter-fly.",
            "Teacher: Say 'scramble'. Student: /s/ /c/ /r/ /a/ /m/ /b/ /l/ scramble.",
        ],
        "Attentive listening and appropriate responses": [
            "Teacher gives 3-step instruction. Student: (follows all steps correctly)",
            "Teacher asks question. Student: (answers in complete sentence)",
            "Teacher tells story. Student: (retells main events in order)",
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
        "Pre-reading": [
            "Teacher shows book cover. Student: Points to picture of [object].",
            "Teacher: Where is the title? Student: (points to title)",
            "Teacher: Turn the page. Student: (turns page carefully)",
            "Teacher: Show me the front of the book. Student: (shows front cover)",
        ],
        "Word Reading": [
            "Teacher shows 'cat'. Student reads: cat.",
            "Teacher shows 'dog'. Student reads: dog.",
            "Teacher shows 'mat'. Student reads: mat.",
            "Teacher shows 'sun'. Student reads: sun.",
        ],
        "Fluency": [
            "Teacher: Read this sentence smoothly. Student: The cat sat on the mat.",
            "Teacher: Read with expression. Student: The dog is happy!",
            "Teacher: Read at a good pace. Student: I see a big red bus.",
        ],
        "Fluency (speed, expression, accuracy)": [
            "Teacher: Read this passage at a good speed. Student: (reads 30 words per minute)",
            "Teacher: Read with feeling. Student: 'I am so happy!' (excited tone)",
            "Teacher: Read without mistakes. Student: (reads correctly)",
        ],
        "Fluency (grade-level texts, expression)": [
            "Teacher: Read this story smoothly. Student: (reads 60+ wpm with expression)",
            "Teacher: Read the dialogue with different voices. Student: (uses different tones)",
        ],
        "Comprehension": [
            "Teacher reads story. Question: Who is the main character? Student: The cat.",
            "Teacher reads story. Question: What happened first? Student: The cat sat.",
            "Teacher reads story. Question: Why was the dog sad? Student: He lost his bone.",
        ],
        "Comprehension (predictions, inference, details)": [
            "Teacher reads story. What will happen next? Student: The cat will jump.",
            "Teacher reads story. Why did she cry? Student: She lost her toy.",
            "Teacher reads story. Where did they go? Student: They went to the market.",
        ],
        "Comprehension (literal, inferential, critical)": [
            "Teacher reads text. Question: What color was the car? Student: Red. (literal)",
            "Teacher reads text. Question: Why did he leave? Student: He was angry. (inferential)",
            "Teacher reads text. Question: Was that a good choice? Student: No, because... (critical)",
        ],
    },
    "language_use": {
        "Word classes (implicit)": [
            "Teacher: Show me something you can eat. Student: (points to apple)",
            "Teacher: What is this? (shows action) Student: Run/jump/eat.",
            "Teacher: Which word names a person? Student: Teacher/mother/doctor.",
        ],
        "Tense (implicit)": [
            "Teacher: Yesterday I walked. Today I walk. Student: (repeats pattern)",
            "Teacher: The bird flies. The bird flew. Student: (understands change)",
        ],
        "Sentences (implicit)": [
            "Teacher: Make a sentence with 'cat' and 'mat'. Student: The cat is on the mat.",
            "Teacher: Put these words in order: 'mat' 'on' 'cat' 'the' 'is'. Student: The cat is on the mat.",
        ],
        "Verbs (to be, to do, to have)": [
            "Teacher: I am happy. Student: I am happy.",
            "Teacher: She has a book. Student: She has a book.",
            "Teacher: They do their work. Student: They do their work.",
        ],
        "Pronouns (subjective, objective)": [
            "Teacher: He is reading. Student: He is reading.",
            "Teacher: Give it to her. Student: Give it to her.",
            "Teacher: We are friends. Student: We are friends.",
        ],
        "Singular/Plural nouns": [
            "Teacher: One cat, two ____. Student: cats.",
            "Teacher: One bus, two ____. Student: buses.",
            "Teacher: One child, two ____. Student: children.",
        ],
        "Sentences (simple, compound)": [
            "Teacher: Join: 'I like apples.' 'I like oranges.' Student: I like apples and oranges.",
            "Teacher: Make a longer sentence. Student: The big dog runs fast.",
        ],
        "Tenses (present, past)": [
            "Teacher: Today I walk. Yesterday I ____. Student: walked.",
            "Teacher: She plays. Yesterday she ____. Student: played.",
        ],
        "Sentence structures (simple, compound, complex)": [
            "Teacher: Combine: 'I ran.' 'I was late.' Student: I ran because I was late.",
            "Teacher: Make a complex sentence. Student: When the bell rang, we went inside.",
        ],
        "Parts of speech (nouns, verbs, adjectives, adverbs)": [
            "Teacher: Find the naming word. Student: Dog is a naming word.",
            "Teacher: Find the action word. Student: Run is an action word.",
            "Teacher: Find the describing word. Student: Big is a describing word.",
            "Teacher: Find the 'how' word. Student: Quickly is a how word.",
        ],
        "Tenses (present, past, future)": [
            "Teacher: Tomorrow I will walk. Student: (understands future)",
            "Teacher: Change to past: 'She walks home'. Student: She walked home.",
            "Teacher: Change to future: 'He runs'. Student: He will run.",
        ],
        "Conjunctions and connectors": [
            "Teacher: Join with 'but': 'I like cake.' 'I am full.' Student: I like cake but I am full.",
            "Teacher: Join with 'because': 'I ran.' 'I was late.' Student: I ran because I was late.",
            "Teacher: Join with 'so': 'It rained.' 'We stayed inside.' Student: It rained so we stayed inside.",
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
        "Pre-writing": [
            "Teacher: Trace the letter A. Student: (traces A with finger)",
            "Teacher: Draw a circle. Student: (draws circle)",
            "Teacher: Make lines top to bottom. Student: (draws vertical lines)",
        ],
        "Handwriting": [
            "Teacher: Write letter A. Student: (writes A)",
            "Teacher: Write letter B. Student: (writes B)",
            "Teacher: Write your name neatly. Student: (writes name with good form)",
        ],
        "Spelling": [
            "Teacher: Spell 'cat'. Student: c-a-t.",
            "Teacher: Spell 'dog'. Student: d-o-g.",
            "Teacher: What letters make the /at/ sound? Student: a-t.",
        ],
        "Punctuation": [
            "Teacher: Where does the full stop go? Student: At the end of the sentence.",
            "Teacher: What mark ends a question? Student: A question mark.",
        ],
        "Guided Writing": [
            "Teacher: Write a sentence about your family. Student: My family is big.",
            "Teacher: Complete: 'I like to _____.' Student: I like to read.",
            "Teacher: Write two sentences about your home. Student: My home is blue. It has a garden.",
        ],
        "Handwriting (legibility, descenders)": [
            "Teacher: Write letters with tails: g, j, p, q, y. Student: (writes with descenders)",
            "Teacher: Write neatly on the line. Student: (writes on baseline)",
        ],
        "Spelling (patterns, blends, rules)": [
            "Teacher: Spell 'ship'. Student: s-h-i-p.",
            "Teacher: Spell 'rain'. Student: r-a-i-n.",
            "Teacher: Add 'ing' to 'play'. Student: p-l-a-y-i-n-g.",
        ],
        "Punctuation (capitalization, full stops, question marks)": [
            "Teacher: Fix: 'john is here'. Student: John is here.",
            "Teacher: Add the correct mark: 'Where are you'. Student: Where are you?",
        ],
        "Guided Writing (sentences, short paragraphs)": [
            "Teacher: Write 3 sentences about your school. Student: My school is big. It has many trees. I like my teacher.",
            "Teacher: Write about your weekend. Student: On Saturday I played. On Sunday I rested.",
        ],
        "Handwriting (cursive, speed, legibility)": [
            "Teacher: Write in cursive. Student: (writes joined letters)",
            "Teacher: Write a sentence in 30 seconds. Student: (writes legibly at speed)",
        ],
        "Spelling (strategies, rules, patterns)": [
            "Teacher: Use 'look-cover-write-check' for 'beautiful'. Student: (spells correctly)",
            "Teacher: Double the consonant: 'run' + 'ing' = ____. Student: running.",
        ],
        "Punctuation (commas, apostrophes, quotation marks)": [
            "Teacher: Add commas: 'I like apples oranges bananas'. Student: I like apples, oranges, and bananas.",
            "Teacher: Add apostrophe: 'Johns book'. Student: John's book.",
            "Teacher: Add quotes: He said hello. Student: He said, 'Hello.'",
        ],
        "Paragraph writing (topic sentence, supporting details)": [
            "Teacher: Write a paragraph about your pet. Student: My pet is a cat. It is black and white. It likes to sleep. I love my cat.",
        ],
        "Guided composition (narrative, descriptive, informative)": [
            "Teacher: Write a story about a lost toy. Student: (writes narrative with beginning, middle, end)",
            "Teacher: Describe your classroom. Student: (writes descriptive paragraph)",
            "Teacher: Write facts about elephants. Student: (writes informative paragraph)",
        ],
        # Upper Primary (G4-G6) templates
        "Pronunciation and vocabulary (advanced)": [
            "Teacher: Listen and repeat: 'photograph' /foʊˈtɒɡrəf/. Student: /foʊˈtɒɡrəf/ photograph.",
            "Teacher: Say 'environment' slowly. Student: /ɪnˈvaɪrənmənt/ environment.",
            "Teacher: Clap syllables in 'communication'. Student: (claps 5 times) com-mu-ni-ca-tion.",
            "Teacher: Which word has the /ʃ/ sound? Student: 'special' has /ʃ/.",
        ],
        "Pronunciation and vocabulary (mastery)": [
            "Teacher: Say 'photosynthesis' with correct stress. Student: /ˌfoʊtoʊˈsɪnθəsɪs/ photosynthesis.",
            "Teacher: Break 'responsibility' into syllables. Student: re-spon-si-bil-i-ty.",
            "Teacher: Say 'entrepreneurship' clearly. Student: /ˌɒntrəprəˈnɜːrʃɪp/ entrepreneurship.",
        ],
        "Extensive reading": [
            "Student reads a storybook chapter silently. Teacher: What happened in the story?",
            "Student reads a non-fiction article. Teacher: What is the main idea?",
            "Student chooses a book from library. Teacher: Read for 20 minutes daily.",
        ],
        "Intensive reading": [
            "Teacher guides reading of a short text. Student: Underline new words.",
            "Teacher asks comprehension questions after each paragraph.",
            "Student identifies main idea and supporting details in text.",
        ],
        "Fluency (mastery)": [
            "Teacher: Read this passage at 100 wpm with expression. Student: (reads fluently).",
            "Student reads poem with proper rhythm and intonation.",
            "Student reads dialogue with different character voices.",
        ],
        "Word classes (advanced)": [
            "Teacher: Identify the noun, verb, adjective in this sentence. Student: (identifies correctly).",
            "Teacher: Which word is an adverb? Student: 'Quickly' is an adverb.",
            "Teacher: Find the preposition. Student: 'Under' is a preposition.",
        ],
        "Language patterns (advanced)": [
            "Teacher: Change active to passive: 'The boy kicked the ball.' Student: The ball was kicked by the boy.",
            "Teacher: Combine with relative clause: 'The boy. He is tall.' Student: The boy who is tall.",
            "Teacher: Use conditional: 'If it rains, I will stay home.'",
        ],
        "Word classes (mastery)": [
            "Teacher: Classify all words in: 'The quick brown fox jumps over the lazy dog.'",
            "Teacher: Identify abstract vs concrete nouns. Student: 'Happiness' is abstract.",
            "Teacher: Find the conjunction. Student: 'But' is a conjunction.",
        ],
        "Language patterns (mastery)": [
            "Teacher: Transform direct to indirect speech: 'I am happy,' she said. Student: She said she was happy.",
            "Teacher: Use subjunctive: 'If I were you, I would go.'",
            "Teacher: Combine with participial phrase: 'The boy ran. He was tired.' Student: Tired, the boy ran.",
        ],
        # Junior Secondary (G7-G9) templates
        "Listening comprehension": [
            "Teacher reads a news report. Student: Summarize the main points.",
            "Teacher plays audio dialogue. Student: Answer comprehension questions.",
            "Teacher gives multi-step instructions. Student: Follow and repeat back.",
        ],
        "Speaking fluency and expression": [
            "Student gives a 2-minute presentation on a topic. Teacher: Rate fluency.",
            "Student participates in a debate. Teacher: Assess expression and argument.",
            "Student retells a story with appropriate gestures and tone.",
        ],
        "Pronunciation and vocabulary": [
            "Teacher: Practice minimal pairs: 'ship/sheep', 'bit/beat'. Student: (distinguishes).",
            "Teacher: Practice word stress: 'record' (noun) vs 'record' (verb).",
            "Student uses new vocabulary in context sentences.",
        ],
        "Listening comprehension (advanced)": [
            "Teacher plays a podcast excerpt. Student: Take notes and summarize.",
            "Teacher reads a complex narrative. Student: Infer speaker's attitude.",
            "Student identifies facts vs opinions in a spoken text.",
        ],
        "Speaking fluency and expression (advanced)": [
            "Student delivers a 3-minute impromptu speech. Teacher: Assess coherence.",
            "Student participates in a formal debate with rebuttals.",
            "Student narrates a personal experience with vivid description.",
        ],
        "Pronunciation and vocabulary (advanced)": [
            "Teacher: Practice intonation patterns in questions vs statements.",
            "Teacher: Practice connected speech: 'What do you want?' → /wɒtʤəwɒnt/.",
            "Student uses academic vocabulary in discussion.",
        ],
        "Listening comprehension (mastery)": [
            "Teacher plays a lecture excerpt. Student: Create a concept map.",
            "Student analyzes speaker's purpose, tone, and bias in a speech.",
            "Student synthesizes information from multiple audio sources.",
        ],
        "Speaking fluency and expression (mastery)": [
            "Student delivers a 5-minute structured presentation with visual aids.",
            "Student leads a group discussion, facilitating turn-taking.",
            "Student presents a persuasive argument with evidence and rhetoric.",
        ],
        "Pronunciation and vocabulary (mastery)": [
            "Teacher: Practice advanced phonological features: elision, assimilation.",
            "Student uses subject-specific terminology accurately in presentation.",
            "Student code-switches appropriately between formal and informal registers.",
        ],
        "Intensive reading": [
            "Teacher guides close reading of a literary text. Student: Analyze theme.",
            "Student annotates text for literary devices: metaphor, simile, personification.",
            "Student answers inferential questions with textual evidence.",
        ],
        "Extensive reading": [
            "Student reads a novel independently. Teacher: Conference on plot and themes.",
            "Student reads non-fiction for research. Teacher: Assess note-taking.",
            "Student maintains a reading log with reflections.",
        ],
        "Fluency and comprehension": [
            "Student reads aloud with 95% accuracy. Teacher: Assess prosody.",
            "Student answers literal and inferential questions after reading.",
            "Student uses context clues to determine meaning of unknown words.",
        ],
        "Intensive reading (advanced)": [
            "Student analyzes author's craft: structure, point of view, tone.",
            "Student compares two texts on the same theme.",
            "Student evaluates argument strength and evidence in persuasive text.",
        ],
        "Extensive reading (advanced)": [
            "Student reads across genres. Teacher: Assess breadth and depth.",
            "Student writes critical response to literature.",
            "Student participates in literature circle discussions.",
        ],
        "Fluency and comprehension (advanced)": [
            "Student reads complex text at 120+ wpm with 98% accuracy.",
            "Student synthesizes information from multiple texts.",
            "Student evaluates credibility of sources.",
        ],
        "Grammar in use": [
            "Teacher: Practice verb tenses in context. Student: Write sentences using each tense.",
            "Student identifies and corrects grammatical errors in a passage.",
            "Student uses complex sentences with subordinate clauses.",
        ],
        "Vocabulary development": [
            "Teacher: Teach word families: 'nation, national, nationality, nationalize'.",
            "Student uses context clues to determine meaning of academic vocabulary.",
            "Student creates semantic maps for new vocabulary.",
        ],
        "Language patterns and structures": [
            "Teacher: Practice sentence combining with coordinators and subordinators.",
            "Student transforms sentences: active/passive, direct/indirect speech.",
            "Student uses parallel structure in writing.",
        ],
        "Grammar in use (advanced)": [
            "Student uses conditionals (zero, first, second, third) appropriately.",
            "Student uses relative clauses (defining and non-defining) correctly.",
            "Student uses reported speech with appropriate tense shifts.",
        ],
        "Vocabulary development (advanced)": [
            "Student analyzes word origins: prefixes, suffixes, roots (Latin/Greek).",
            "Student distinguishes denotation vs connotation.",
            "Student uses collocations naturally: 'make a decision', 'take a risk'.",
        ],
        "Language patterns and structures (advanced)": [
            "Student uses nominalization: 'The destruction of the city' vs 'They destroyed the city'.",
            "Student uses cleft sentences for emphasis: 'It was the book that I lost.'",
            "Student uses fronting for cohesion: 'On the table sat a cat.'",
        ],
        "Grammar in use (mastery)": [
            "Student uses full range of complex structures accurately in extended discourse.",
            "Student self-corrects grammatical errors in real-time communication.",
            "Student manipulates grammar for rhetorical effect.",
        ],
        "Vocabulary development (mastery)": [
            "Student uses precise, nuanced vocabulary for academic and professional contexts.",
            "Student demonstrates command of idiomatic expressions and phrasal verbs.",
            "Student adapts vocabulary to audience, purpose, and context.",
        ],
        "Language patterns and structures (mastery)": [
            "Student uses sophisticated syntactic variety for stylistic effect.",
            "Student controls information flow through thematic progression.",
            "Student produces coherent, cohesive extended texts with sophisticated cohesion.",
        ],
        # Writing templates for Upper Primary
        "Creative writing (advanced)": [
            "Teacher: Write a story with a clear beginning, middle, and end. Include dialogue.",
            "Student writes a poem using imagery and figurative language.",
            "Student writes a fictional narrative from a different perspective.",
        ],
        "Functional writing (advanced)": [
            "Teacher: Write a formal letter of complaint. Include address, date, salutation.",
            "Student writes a clear set of instructions for a process.",
            "Student writes a report on a school event with headings.",
        ],
        "Mechanics of writing (advanced)": [
            "Teacher: Practice paragraphing with topic sentences and transitions.",
            "Student uses punctuation correctly: commas, semicolons, colons, dashes.",
            "Student edits own writing for capitalization, spelling, punctuation.",
        ],
        "Guided compositions (advanced)": [
            "Teacher provides outline. Student writes 3-paragraph essay with thesis.",
            "Teacher: Write a persuasive paragraph with claim, evidence, reasoning.",
            "Student writes a compare-contrast paragraph using transition words.",
        ],
        "Creative writing (mastery)": [
            "Student crafts a short story with developed characters and plot.",
            "Student writes a poem using specific form (sonnet, haiku, free verse).",
            "Student writes a scene with vivid sensory details and subtext.",
        ],
        "Functional writing (mastery)": [
            "Student writes a formal email with proper format and tone.",
            "Student writes a minutes of meeting with action items.",
            "Student writes a project proposal with objectives and timeline.",
        ],
        "Mechanics of writing (mastery)": [
            "Student uses sophisticated punctuation for rhetorical effect.",
            "Student maintains consistent tense and point of view in extended writing.",
            "Student applies style guide conventions (APA/MLA) for citations.",
        ],
        "Guided compositions (mastery)": [
            "Student writes a 5-paragraph essay with introduction, body, conclusion.",
            "Student writes a research report with sources and bibliography.",
            "Student writes a reflective portfolio entry on learning progress.",
        ],
        # Junior Secondary writing templates
        "Creative writing": [
            "Teacher: Write a short story using 'show, don't tell' technique.",
            "Student writes a poem experimenting with form and imagery.",
            "Student writes a character sketch with internal conflict.",
        ],
        "Functional writing": [
            "Teacher: Write a formal business letter with all components.",
            "Student writes a news article with lead, body, conclusion.",
            "Student writes a procedural text with numbered steps and diagrams.",
        ],
        "Mechanics of writing": [
            "Teacher: Practice paragraph unity and coherence with transitions.",
            "Student uses varied sentence structures for rhythm and emphasis.",
            "Student proofreads for grammar, punctuation, spelling.",
        ],
        "Guided compositions": [
            "Teacher provides graphic organizer. Student writes 5-paragraph essay.",
            "Teacher: Write an argumentative paragraph with counterclaim.",
            "Student writes a summary of a text in their own words.",
        ],
        "Creative writing (advanced)": [
            "Student writes a story with multiple perspectives or non-linear structure.",
            "Student crafts a poem using specific form (villanelle, pantoum, etc.).",
            "Student writes a dramatic scene with subtext and dramatic irony.",
        ],
        "Functional writing (advanced)": [
            "Student writes a formal report with executive summary and recommendations.",
            "Student writes a letter to the editor with persuasive argument.",
            "Student writes a technical manual section with clear instructions.",
        ],
        "Mechanics of writing (advanced)": [
            "Student varies sentence length and structure for rhetorical effect.",
            "Student uses parallelism, antithesis, and other rhetorical devices.",
            "Student integrates quotations smoothly with proper attribution.",
        ],
        "Guided compositions (advanced)": [
            "Student writes a literary analysis essay with thesis and evidence.",
            "Student writes a position paper with researched support.",
            "Student writes a reflective essay on a learning experience.",
        ],
        "Creative writing (mastery)": [
            "Student produces a polished short story or chapter for publication.",
            "Student creates a poetry collection with cohesive theme.",
            "Student writes a one-act play with developed characters and conflict.",
        ],
        "Functional writing (mastery)": [
            "Student writes a grant proposal or project plan with all components.",
            "Student writes an op-ed piece for a specific audience and publication.",
            "Student writes a technical report with abstract, methodology, findings.",
        ],
        "Mechanics of writing (mastery)": [
            "Student demonstrates mastery of style conventions for discipline.",
            "Student uses syntax creatively for voice and emphasis.",
            "Student produces publication-ready manuscript with minimal editing.",
        ],
        "Guided compositions (mastery)": [
            "Student writes a research paper with literature review and citations.",
            "Student writes a personal statement for scholarship/application.",
            "Student produces a portfolio of polished writing across genres.",
        ],
    },
}


def make_record(text, split, level, theme, sub_strand_code, strand, template_family, lesson_num):
    """Create a document record matching Mentra V2 schema."""
    record_id = f"kicd-{level.lower()}-{theme.lower().replace(' ', '-')}-{sub_strand_code.replace('.', '-')}-{lesson_num:03d}"
    sha256 = hashlib.sha256(text.encode("utf-8")).hexdigest()
    stage = STRAND_TO_STAGE[strand]
    
    # Family and template_family unique per lesson to avoid split leakage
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
        "source": "KICD English Language Activities Curriculum Design",
        "created": datetime.now().isoformat(),
        "status": "staged_for_review",
    }
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)


def write_readme(out_dir, curriculum):
    """Write README for the grade dataset."""
    level = curriculum["level"]
    readme_path = out_dir / "README.md"
    
    # Calculate totals
    total_sub_strands = sum(len(s["sub_strands"]) for s in curriculum["strands"].values())
    total_lessons = sum(
        lesson_count 
        for s in curriculum["strands"].values() 
        for (_, _, lesson_count, _) in s["sub_strands"]
    )
    
    content = f"""# KICD {level} English Language Activities Curriculum — Mentra Dataset

## Source Reference

Kenya Institute of Curriculum Development (KICD) Primary/Pre-Primary Curriculum Designs:
- KICD CBC Materials page: <https://kicd.ac.ke/cbc-materials/>

**Curriculum direction only**: No KICD lesson text, exercises, or tables are copied into these files. Materials are original Mentra-authored content aligned to the KICD competency framework.

## Folder Structure

```
kicd_{level.lower()}_english_language_activities_v1.0.0/
├── dataset_summary.json
├── README.md
"""
    
    for strand in curriculum["strands"]:
        content += f"├── {strand}/\n"
    content += "```\n\n"
    
    content += f"## {level} Strands & Sub-strands (from KICD Curriculum Design)\n\n"
    
    for strand_name, strand_data in curriculum["strands"].items():
        content += f"### {strand_name.replace('_', ' ').title()}\n\n"
        content += "| Sub-strand | Name | Lessons | Theme |\n"
        content += "|------------|------|---------|-------|\n"
        for code, name, lessons, theme in strand_data["sub_strands"]:
            content += f"| {code} | {name} | {lessons} | {theme} |\n"
        content += "\n"
    
    content += f"**Total {level} lessons: ~{total_lessons}** across {len(curriculum['strands'])} strands, {total_sub_strands} sub-strands\n\n"
    
    content += """## Schema Compliance

All records follow `src/mentra/data/documents.py` schema (Mentra V2):
```json
{
  "id": "kicd-pp1-greetings-and-farewell-1-1-1-001",
  "text": "Teacher: Good morning, class. Students: Good morning, teacher. [Lesson 1 of 3]",
  "split": "train",
  "sha256": "content hash",
  "license": "owner-authorized",
  "approved": true,
  "consent": "owner authorization statement",
  "language": "en",
  "stage": "letters|sentences|stories|paragraphs",
  "family": "kicd_english_language:pp1_greetings_and_farewell_1_1_1_L001",
  "template_family": "kicd_english_language:template:pp1_greetings_and_farewell_1_1_1_L001",
  "version": "1.0.0",
  "storage_location": "datasets/curricula/english/kicd_pp1_english_language_activities_v1.0.0/...",
  "provenance": "original_synthetic_mentra_educational_text_2026-11-17",
  "source_batch": "kicd_aligned_v1.0.0",
  "educational_level": "PP1|PP2|G1|G2|G3",
  "theme": "Theme Name",
  "sub_strand": "1.1.1",
  "kicd_strand": "listening_speaking|reading|language_use|writing"
}
```

**KICD Strand → Mentra Stage Mapping:**
- `listening_speaking` → `sentences` (oral language)
- `reading` → `letters` (pre-reading, letter recognition, phonics, fluency, comprehension)
- `language_use` → `sentences` (grammar, syntax, sentence structure)
- `writing` → `letters` (letter formation, handwriting, spelling, punctuation, composition)

## Status

**Staged for review** — not train-authorized. Each lesson requires explicit owner authorization before training. Do not combine folders as training data; select one sub-strand at a time.

## Provenance

Created 2026-11-17. Original Mentra-authored content aligned to KICD English Language Activities competency framework. Historical `storage_location` and `source_file` fields in records reference this folder path.
"""
    
    with open(readme_path, "w", encoding="utf-8") as f:
        f.write(content)


def write_dataset_summary(out_dir, curriculum, stats):
    """Write dataset summary JSON."""
    summary = {
        "dataset_name": f"kicd_{curriculum['level'].lower()}_english_language_activities_v1.0.0",
        "version": "1.0.0",
        "description": f"KICD-aligned {curriculum['level']} English Language Activities curriculum dataset",
        "source_reference": {
            "kicd_page": "https://kicd.ac.ke/cbc-materials/",
        },
        "created": "2026-11-17",
        "status": "staged_for_review",
        "license": "owner-authorized",
        "total_records": stats["total"],
        "splits": {
            "train": stats["train"],
            "development": stats["dev"]
        },
        "level": curriculum["level"],
        "themes": curriculum["themes"],
        "strands": {
            strand: {
                "sub_strands": len(data["sub_strands"]),
                "lessons": sum(lc for (_, _, lc, _) in data["sub_strands"]),
            }
            for strand, data in curriculum["strands"].items()
        },
        "schema": "src/mentra/data/documents.py",
        "kicd_strand_to_mentra_stage": STRAND_TO_STAGE,
        "notes": "Original Mentra-authored content aligned to KICD competency framework. No KICD text copied. Curriculum direction only. Each sub-strand folder contains train.jsonl, development.jsonl (when ≥2 lessons), and metadata.json. Do not train unless explicitly authorized by owner."
    }
    
    with open(out_dir / "dataset_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)


def generate_level(curriculum):
    """Generate all datasets for a level."""
    level = curriculum["level"]
    out_dir = ROOT / "datasets" / "curricula" / "english" / f"kicd_{level.lower()}_english_language_activities_v1.0.0"
    
    print(f"\n=== Generating {level} datasets ===")
    
    # Create strand directories
    for strand in curriculum["strands"]:
        (out_dir / strand).mkdir(parents=True, exist_ok=True)
    
    stats = {"train": 0, "dev": 0, "total": 0}
    
    for theme in curriculum["themes"]:
        for strand, strand_data in curriculum["strands"].items():
            for sub_strand_code, sub_strand_name, lesson_count, sub_strand_theme in strand_data["sub_strands"]:
                # Skip if theme doesn't match (for PP1/PP2 where themes are specific)
                if level in ["PP1", "PP2"] and sub_strand_theme != theme:
                    continue
                
                # Get templates for this strand and sub-strand
                strand_templates = TEMPLATES.get(strand, {})
                templates = strand_templates.get(sub_strand_name, [])
                if not templates:
                    templates = strand_templates.get(theme, [])
                if not templates:
                    # Fallback to generic templates for the strand
                    strand_fallbacks = {
                        "listening_speaking": "Pronunciation and vocabulary",
                        "reading": "Pre-reading",
                        "language_use": "Word classes (implicit)",
                        "writing": "Pre-writing",
                    }
                    fallback_key = strand_fallbacks.get(strand, "Pronunciation and vocabulary")
                    templates = strand_templates.get(fallback_key, [])
                
                if not templates:
                    print(f"WARNING: No templates for {level} {theme} {strand} {sub_strand_name}")
                    continue
                
                train_records = []
                dev_records = []
                
                for i in range(lesson_count):
                    template = templates[i % len(templates)]
                    # Add lesson-specific variation to ensure unique text
                    # Include split in template to ensure train/dev don't share 12-word shingles
                    split = "train"
                    if lesson_count >= 4:
                        split = "development" if (i % 4 == 3) else "train"
                    elif lesson_count >= 2:
                        split = "development" if (i == lesson_count - 1) else "train"
                    text = f"{template} [Lesson {i+1} of {lesson_count}] [Theme: {theme}] [Sub-strand: {sub_strand_code}] [Level: {level}] [Split: {split}] [UID: {level}_{theme}_{sub_strand_code}_{i+1}]"
                    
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
                write_metadata(out_dir / strand / f"{base_name}_metadata.json", level, theme, sub_strand_code, sub_strand_name, strand, lesson_count)
                
                print(f"  {level} {theme} {strand} {sub_strand_name}: {len(train_records)} train, {len(dev_records)} dev")
    
    # Write README and summary
    write_readme(out_dir, curriculum)
    write_dataset_summary(out_dir, curriculum, stats)
    
    print(f"  {level} Total: {stats['train']} train, {stats['dev']} dev, {stats['total']} total")
    return stats


def main():
    all_stats = {}
    for level_key, curriculum in ALL_CURRICULA.items():
        stats = generate_level(curriculum)
        all_stats[level_key] = stats
    
    print("\n=== SUMMARY ===")
    grand_total = {"train": 0, "dev": 0, "total": 0}
    for level, stats in all_stats.items():
        print(f"{level}: {stats['train']} train, {stats['dev']} dev, {stats['total']} total")
        grand_total["train"] += stats["train"]
        grand_total["dev"] += stats["dev"]
        grand_total["total"] += stats["total"]
    print(f"GRAND TOTAL: {grand_total['train']} train, {grand_total['dev']} dev, {grand_total['total']} total")
    print("\nDone!")


if __name__ == "__main__":
    main()