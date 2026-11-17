#!/usr/bin/env python3
"""
KICD Teaching Procedures - Comprehensive procedural curriculum for English (PP1-G9).
Each sub-strand has an encoded teaching procedure with steps: model → practice → feedback → assess.
"""

import hashlib
import json
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional
from enum import Enum
from pathlib import Path
from datetime import datetime


class ProcedureType(Enum):
    """Types of teaching procedures per KICD pedagogy"""
    CONCEPT_FORMATION = "concept_formation"
    SKILL_DRILL = "skill_drill"
    GUIDED_DISCOVERY = "guided_discovery"
    MODEL_PRACTICE = "model_practice"
    SCAFFOLDED_PRODUCTION = "scaffolded_production"
    FEEDBACK_CORRECTION = "feedback_correction"


@dataclass
class TeachingStep:
    step_type: str
    actor: str
    action: str
    content: str
    success_criteria: Optional[str] = None
    correction_rule: Optional[str] = None


@dataclass
class TeachingProcedure:
    sub_strand_code: str
    sub_strand_name: str
    grade: str
    strand: str
    procedure_type: ProcedureType
    learning_outcome: str
    steps: List[TeachingStep]
    mastery_criteria: str
    prerequisites: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict:
        return {
            "sub_strand_code": self.sub_strand_code,
            "sub_strand_name": self.sub_strand_name,
            "grade": self.grade,
            "strand": self.strand,
            "procedure_type": self.procedure_type.value,
            "learning_outcome": self.learning_outcome,
            "steps": [
                {
                    "step_type": s.step_type,
                    "actor": s.actor,
                    "action": s.action,
                    "content": s.content,
                    "success_criteria": s.success_criteria,
                    "correction_rule": s.correction_rule
                }
                for s in self.steps
            ],
            "mastery_criteria": self.mastery_criteria,
            "prerequisites": self.prerequisites
        }


# ============================================================
# PP1 Procedures
# ============================================================
PP1_PROCEDURES = [
    TeachingProcedure(
        sub_strand_code="1.1.1",
        sub_strand_name="Greetings and farewell",
        grade="PP1",
        strand="listening_speaking",
        procedure_type=ProcedureType.MODEL_PRACTICE,
        learning_outcome="Learner uses appropriate greetings and farewells in daily interactions",
        steps=[
            TeachingStep("teacher_model", "teacher", "model_greeting",
                        "Teacher: Good morning, class. Students: Good morning, teacher."),
            TeachingStep("teacher_model", "teacher", "model_farewell",
                        "Teacher: Goodbye, children. Students: Goodbye, teacher."),
            TeachingStep("student_practice", "student", "choral_response",
                        "Class responds to: Good morning / Good afternoon / Goodbye"),
            TeachingStep("student_practice", "student", "individual_response",
                        "Each student greets teacher individually"),
            TeachingStep("teacher_feedback", "teacher", "correct_pronunciation",
                        "Teacher corrects: 'Say good MOR-ning' if mispronounced",
                        correction_rule="model_correct_form_then_student_repeats"),
            TeachingStep("check_mastery", "teacher", "assess_greeting_variety",
                        "Student uses 3 different greetings appropriately across day",
                        success_criteria="uses 3+ greetings correctly in context"),
        ],
        mastery_criteria="uses 3+ appropriate greetings/farewells independently across contexts",
        prerequisites=[]
    ),

    TeachingProcedure(
        sub_strand_code="1.1.2",
        sub_strand_name="Time-related greetings and farewell",
        grade="PP1",
        strand="listening_speaking",
        procedure_type=ProcedureType.CONCEPT_FORMATION,
        learning_outcome="Learner selects appropriate greeting for time of day",
        steps=[
            TeachingStep("teacher_model", "teacher", "introduce_time_concept",
                        "Teacher shows sun rising: 'Morning - Good morning!'"),
            TeachingStep("teacher_model", "teacher", "introduce_afternoon",
                        "Teacher shows sun high: 'Afternoon - Good afternoon!'"),
            TeachingStep("teacher_model", "teacher", "introduce_evening",
                        "Teacher shows sun setting: 'Evening - Good evening!'"),
            TeachingStep("student_practice", "student", "match_time_greeting",
                        "Teacher shows picture → student says correct greeting"),
            TeachingStep("teacher_feedback", "teacher", "correct_time_match",
                        "If wrong: 'Look at the sun. Is it morning or afternoon?'",
                        correction_rule="scaffold_with_visual_cue"),
            TeachingStep("check_mastery", "teacher", "assess_time_accuracy",
                        "Student matches 3/3 time-greeting pairs correctly",
                        success_criteria="3/3 correct across 2 sessions"),
        ],
        mastery_criteria="selects correct time-appropriate greeting 3/3 times across contexts",
        prerequisites=["1.1.1"]
    ),

    TeachingProcedure(
        sub_strand_code="1.2.1",
        sub_strand_name="Reading readiness",
        grade="PP1",
        strand="reading",
        procedure_type=ProcedureType.GUIDED_DISCOVERY,
        learning_outcome="Learner demonstrates book awareness and print concepts",
        steps=[
            TeachingStep("teacher_model", "teacher", "book_orientation",
                        "Teacher: 'This is the front cover. Title here. Author here.'"),
            TeachingStep("student_practice", "student", "identify_book_parts",
                        "Student points to: cover, title, author, spine"),
            TeachingStep("teacher_model", "teacher", "directionality",
                        "Teacher sweeps finger left-to-right: 'We read this way.'"),
            TeachingStep("student_practice", "student", "track_direction",
                        "Student moves finger left-to-right across line"),
            TeachingStep("teacher_feedback", "teacher", "correct_direction",
                        "If right-to-left: 'Start here (points left). Go this way.'",
                        correction_rule="physical_guidance_left_to_right"),
            TeachingStep("check_mastery", "teacher", "assess_book_handling",
                        "Student: holds book upright, turns pages gently, tracks left-to-right",
                        success_criteria="all 3 behaviors observed independently"),
        ],
        mastery_criteria="handles book correctly, identifies parts, tracks left-to-right independently",
        prerequisites=[]
    ),

    TeachingProcedure(
        sub_strand_code="1.3.1",
        sub_strand_name="Print awareness",
        grade="PP1",
        strand="writing",
        procedure_type=ProcedureType.MODEL_PRACTICE,
        learning_outcome="Learner recognizes that print carries meaning and distinguishes letters from pictures",
        steps=[
            TeachingStep("teacher_model", "teacher", "letter_vs_picture",
                        "Teacher shows 'A' and apple picture: 'This is a letter. This is a picture.'"),
            TeachingStep("student_practice", "student", "sort_letter_picture",
                        "Student sorts cards: letters one side, pictures other"),
            TeachingStep("teacher_feedback", "teacher", "correct_sort",
                        "If wrong: 'Does this make a sound? Letters make sounds.'",
                        correction_rule="phonemic_cue"),
            TeachingStep("teacher_model", "teacher", "word_boundaries",
                        "Teacher: 'Words have spaces between them. Cat... dog.'"),
            TeachingStep("student_practice", "student", "count_words",
                        "Student claps for each word in: 'I see a cat'"),
            TeachingStep("check_mastery", "teacher", "assess_print_concepts",
                        "Student distinguishes letters/pictures, identifies word boundaries",
                        success_criteria="4/5 sorts correct; claps 3/3 word boundaries"),
        ],
        mastery_criteria="distinguishes print from pictures; identifies word boundaries in 3/3 sentences",
        prerequisites=["1.2.1"]
    ),

    TeachingProcedure(
        sub_strand_code="2.1.1",
        sub_strand_name="Self awareness",
        grade="PP1",
        strand="listening_speaking",
        procedure_type=ProcedureType.MODEL_PRACTICE,
        learning_outcome="Learner identifies and names self and body parts",
        steps=[
            TeachingStep("teacher_model", "teacher", "name_introduction",
                        "Teacher: 'My name is [Name]. What is your name?'"),
            TeachingStep("student_practice", "student", "state_name",
                        "Each student: 'My name is [Name].'"),
            TeachingStep("teacher_model", "teacher", "body_parts",
                        "Teacher touches nose: 'This is my nose. Touch your nose.'"),
            TeachingStep("student_practice", "student", "identify_body_parts",
                        "Teacher names → student touches: eyes, ears, mouth, hands, feet"),
            TeachingStep("teacher_feedback", "teacher", "correct_body_part",
                        "If wrong: 'This is your ear. Touch your nose.' (models)",
                        correction_rule="model_then_student_tries_again"),
            TeachingStep("check_mastery", "teacher", "assess_self_id",
                        "Student states name + identifies 5/5 body parts",
                        success_criteria="name + 5/5 body parts across 2 sessions"),
        ],
        mastery_criteria="states name and identifies 5 body parts independently",
        prerequisites=[]
    ),

    TeachingProcedure(
        sub_strand_code="2.1.2",
        sub_strand_name="Listening for enjoyment",
        grade="PP1",
        strand="listening_speaking",
        procedure_type=ProcedureType.MODEL_PRACTICE,
        learning_outcome="Learner engages with rhymes, songs, and stories",
        steps=[
            TeachingStep("teacher_model", "teacher", "rhyme_model",
                        "Teacher recites rhyme with actions"),
            TeachingStep("student_practice", "student", "rhyme_participation",
                        "Student joins in with actions and words"),
            TeachingStep("teacher_model", "teacher", "song_model",
                        "Teacher sings simple song with gestures"),
            TeachingStep("student_practice", "student", "song_participation",
                        "Student sings along with gestures"),
            TeachingStep("teacher_model", "teacher", "story_listening",
                        "Teacher tells short story with expression"),
            TeachingStep("student_practice", "student", "story_response",
                        "Student: smiles, claps, answers simple questions"),
            TeachingStep("check_mastery", "teacher", "assess_enjoyment",
                        "Student participates in 3/3 activities with engagement",
                        success_criteria="engages in 3/3 listening activities"),
        ],
        mastery_criteria="engages actively in rhymes, songs, and stories",
        prerequisites=[]
    ),

    TeachingProcedure(
        sub_strand_code="2.2.1",
        sub_strand_name="Book handling",
        grade="PP1",
        strand="reading",
        procedure_type=ProcedureType.MODEL_PRACTICE,
        learning_outcome="Learner handles books with care and proper orientation",
        steps=[
            TeachingStep("teacher_model", "teacher", "proper_handling",
                        "Teacher: 'Two hands. Turn pages from corner. Gentle.'"),
            TeachingStep("student_practice", "student", "practice_handling",
                        "Student takes book, opens, turns 3 pages, closes"),
            TeachingStep("teacher_feedback", "teacher", "correct_grip",
                        "If rough: 'Gentle hands. Corner turn.' (models)",
                        correction_rule="hand_over_hand_guidance"),
            TeachingStep("check_mastery", "teacher", "assess_book_care",
                        "Student: 2 hands, corner turns, upright storage",
                        success_criteria="3/3 behaviors observed independently"),
        ],
        mastery_criteria="handles book properly: 2 hands, corner turns, upright storage",
        prerequisites=["1.2.1"]
    ),

    TeachingProcedure(
        sub_strand_code="2.2.2",
        sub_strand_name="Reading posture",
        grade="PP1",
        strand="reading",
        procedure_type=ProcedureType.MODEL_PRACTICE,
        learning_outcome="Learner sits properly and holds book correctly while reading",
        steps=[
            TeachingStep("teacher_model", "teacher", "posture_demo",
                        "Teacher: 'Sit up straight. Hold book at eye level. Feet on floor.'"),
            TeachingStep("student_practice", "student", "posture_practice",
                        "Student demonstrates: upright, book at eye level, feet down"),
            TeachingStep("teacher_feedback", "teacher", "correct_posture",
                        "If slouching: 'Straight back. Book up. Feet down.'",
                        correction_rule="verbal_cue_with_modeling"),
            TeachingStep("check_mastery", "teacher", "assess_posture",
                        "Student maintains posture for 5 minutes of reading",
                        success_criteria="maintains posture for 5 min reading"),
        ],
        mastery_criteria="maintains proper reading posture for sustained period",
        prerequisites=["2.2.1"]
    ),

    TeachingProcedure(
        sub_strand_code="2.3.1",
        sub_strand_name="Scribbling and drawing",
        grade="PP1",
        strand="writing",
        procedure_type=ProcedureType.SCAFFOLDED_PRODUCTION,
        learning_outcome="Learner uses drawing tools to represent self and objects",
        steps=[
            TeachingStep("teacher_model", "teacher", "draw_person",
                        "Teacher draws stick figure: 'Head, body, arms, legs. This is me.'"),
            TeachingStep("student_practice", "student", "draw_self",
                        "Student draws self: 'This is me.'"),
            TeachingStep("teacher_feedback", "teacher", "encourage_details",
                        "Teacher: 'Do you have hair? Eyes? Add them.'"),
            TeachingStep("student_practice", "student", "draw_family",
                        "Student draws family members"),
            TeachingStep("teacher_feedback", "teacher", "label_drawing",
                        "Teacher: 'Write your name. Who is this? Write Mom.'"),
            TeachingStep("check_mastery", "teacher", "assess_drawing_representation",
                        "Student draws recognizable person + labels with scribble/letters",
                        success_criteria="draws person with 3+ parts; attempts labeling"),
        ],
        mastery_criteria="produces recognizable drawings with attempted labeling",
        prerequisites=["1.3.1"]
    ),

    TeachingProcedure(
        sub_strand_code="3.1.1",
        sub_strand_name="Family members",
        grade="PP1",
        strand="listening_speaking",
        procedure_type=ProcedureType.CONCEPT_FORMATION,
        learning_outcome="Learner identifies and names family members",
        steps=[
            TeachingStep("teacher_model", "teacher", "family_vocabulary",
                        "Teacher shows family picture: 'Mother, father, sister, brother, baby.'"),
            TeachingStep("student_practice", "student", "name_family_members",
                        "Teacher points → student names: mother, father, sister, brother"),
            TeachingStep("teacher_feedback", "teacher", "correct_terms",
                        "If 'mama' → 'Yes, mother. Say mother.'",
                        correction_rule="recast_with_standard_term"),
            TeachingStep("student_practice", "student", "own_family",
                        "Student names own family: 'My mother is... My brother is...'"),
            TeachingStep("check_mastery", "teacher", "assess_family_vocab",
                        "Student names 4/4 family members in own family context",
                        success_criteria="4/4 correct in own family description"),
        ],
        mastery_criteria="identifies and names 4+ family members in personal context",
        prerequisites=[]
    ),

    TeachingProcedure(
        sub_strand_code="4.1.1",
        sub_strand_name="Home vocabulary",
        grade="PP1",
        strand="listening_speaking",
        procedure_type=ProcedureType.CONCEPT_FORMATION,
        learning_outcome="Learner names rooms and objects in the home",
        steps=[
            TeachingStep("teacher_model", "teacher", "room_names",
                        "Teacher shows house diagram: 'Kitchen, bedroom, sitting room, bathroom.'"),
            TeachingStep("student_practice", "student", "match_object_room",
                        "Teacher: 'Where do we cook? Kitchen. Where do we sleep? Bedroom.'"),
            TeachingStep("teacher_feedback", "teacher", "correct_location",
                        "If wrong: 'We cook in the kitchen. Say kitchen.'",
                        correction_rule="recast_with_location"),
            TeachingStep("student_practice", "student", "describe_own_home",
                        "Student: 'My kitchen has a stove. My bed is in the bedroom.'"),
            TeachingStep("check_mastery", "teacher", "assess_home_vocab",
                        "Student names 4/4 rooms + 2 objects per room",
                        success_criteria="4 rooms + 2 objects each independently"),
        ],
        mastery_criteria="names 4 rooms and 2 objects per room in personal context",
        prerequisites=[]
    ),

    TeachingProcedure(
        sub_strand_code="5.1.1",
        sub_strand_name="Neighbourhood sounds",
        grade="PP1",
        strand="listening_speaking",
        procedure_type=ProcedureType.GUIDED_DISCOVERY,
        learning_outcome="Learner identifies and names common environmental sounds",
        steps=[
            TeachingStep("teacher_model", "teacher", "sound_identification",
                        "Teacher plays car sound: 'What is this? A car. Vroom vroom.'"),
            TeachingStep("student_practice", "student", "identify_sounds",
                        "Teacher plays: bird, rain, car, dog, bell → student identifies"),
            TeachingStep("teacher_feedback", "teacher", "refine_listening",
                        "If unsure: 'Listen again. Is it an animal or machine?'",
                        correction_rule="categorical_cue_animal_vs_machine"),
            TeachingStep("student_practice", "student", "produce_sounds",
                        "Student imitates: bird tweet, car vroom, rain pitter-patter"),
            TeachingStep("check_mastery", "teacher", "assess_sound_id",
                        "Student identifies 4/5 sounds + produces 3/5",
                        success_criteria="4/5 identification + 3/5 production"),
        ],
        mastery_criteria="identifies 4/5 environmental sounds; produces 3/5 imitations",
        prerequisites=[]
    ),

    TeachingProcedure(
        sub_strand_code="6.1.1",
        sub_strand_name="School routines",
        grade="PP1",
        strand="listening_speaking",
        procedure_type=ProcedureType.MODEL_PRACTICE,
        learning_outcome="Learner follows and describes daily school routines",
        steps=[
            TeachingStep("teacher_model", "teacher", "routine_sequence",
                        "Teacher: 'First we pray. Then we sing. Then we learn.'"),
            TeachingStep("student_practice", "student", "sequence_routines",
                        "Teacher shows 3 pictures → student orders: pray, sing, learn"),
            TeachingStep("teacher_feedback", "teacher", "correct_sequence",
                        "If wrong: 'What do we do first? We pray. Then?'",
                        correction_rule="prompt_first_then_next"),
            TeachingStep("student_practice", "student", "daily_schedule",
                        "Student describes own day: 'Morning: pray. Break: eat. Home time: bye.'"),
            TeachingStep("check_mastery", "teacher", "assess_routine_knowledge",
                        "Student orders 3 routines + describes personal schedule",
                        success_criteria="3/3 sequence + personal description"),
        ],
        mastery_criteria="sequences 3 school routines; describes personal daily schedule",
        prerequisites=[]
    ),

    TeachingProcedure(
        sub_strand_code="2.2.1",
        sub_strand_name="Book handling",
        grade="PP1",
        strand="reading",
        procedure_type=ProcedureType.MODEL_PRACTICE,
        learning_outcome="Learner handles books with care and proper orientation",
        steps=[
            TeachingStep("teacher_model", "teacher", "proper_handling",
                        "Teacher: 'Two hands. Turn pages from corner. Gentle.'"),
            TeachingStep("student_practice", "student", "practice_handling",
                        "Student takes book, opens, turns 3 pages, closes"),
            TeachingStep("teacher_feedback", "teacher", "correct_grip",
                        "If rough: 'Gentle hands. Corner turn.' (models)",
                        correction_rule="hand_over_hand_guidance"),
            TeachingStep("check_mastery", "teacher", "assess_book_care",
                        "Student: 2 hands, corner turns, upright storage",
                        success_criteria="3/3 behaviors observed independently"),
        ],
        mastery_criteria="handles book properly: 2 hands, corner turns, upright storage",
        prerequisites=["1.2.1"]
    ),
]


# ============================================================
# PP2 Procedures
# ============================================================

PP2_PROCEDURES = [
    TeachingProcedure(
        sub_strand_code="2.2.3",
        sub_strand_name="Letter recognition",
        grade="PP2",
        strand="reading",
        procedure_type=ProcedureType.SKILL_DRILL,
        learning_outcome="Learner recognizes and names all 26 letters with corresponding sounds",
        steps=[
            TeachingStep("teacher_model", "teacher", "letter_sound_intro",
                        "Teacher shows 'A': 'Letter A. Sound /a/ as in apple. /a/ /a/ apple.'"),
            TeachingStep("student_practice", "student", "letter_sound_drill",
                        "Flashcards A-Z: student says letter name + sound"),
            TeachingStep("teacher_feedback", "teacher", "correct_sound",
                        "If /e/ for 'a': 'Watch my mouth. /a/ /a/ apple. You try.'",
                        correction_rule="mouth_shape_modeling"),
            TeachingStep("student_practice", "student", "letter_recognition_game",
                        "Teacher says sound → student points to letter"),
            TeachingStep("teacher_feedback", "teacher", "discriminate_similar",
                        "If confuses b/d: 'b has belly. d has back.' (visual + verbal)"),
            TeachingStep("check_mastery", "teacher", "assess_letter_mastery",
                        "Student identifies 26/26 letters + sounds in random order",
                        success_criteria="26/26 letter names + sounds, 2 sessions"),
        ],
        mastery_criteria="identifies all 26 letters + sounds automatically in random order",
        prerequisites=["PP1:1.3.1"]
    ),

    TeachingProcedure(
        sub_strand_code="2.3.1",
        sub_strand_name="Letter writing",
        grade="PP2",
        strand="writing",
        procedure_type=ProcedureType.MODEL_PRACTICE,
        learning_outcome="Learner forms all 26 letters correctly with proper directionality",
        steps=[
            TeachingStep("teacher_model", "teacher", "letter_formation",
                        "Teacher: 'A: Start at top. Down left. Down right. Cross middle.'"),
            TeachingStep("student_practice", "student", "air_writing",
                        "Student writes in air with finger: 'A, B, C...'"),
            TeachingStep("student_practice", "student", "trace_letters",
                        "Student traces dotted letters on paper"),
            TeachingStep("teacher_feedback", "teacher", "correct_formation",
                        "If bottom-up: 'Start at top. Watch me. Top down.'",
                        correction_rule="top_down_modeling"),
            TeachingStep("student_practice", "student", "independent_write",
                        "Student writes A-Z independently on lined paper"),
            TeachingStep("check_mastery", "teacher", "assess_letter_formation",
                        "Student forms 26/26 letters correctly: top-down, proper proportions",
                        success_criteria="26/26 correct formation on lines, 2 sessions"),
        ],
        mastery_criteria="forms all 26 letters correctly with top-down directionality on lines",
        prerequisites=["PP2:2.2.3"]
    ),

    TeachingProcedure(
        sub_strand_code="3.2.2",
        sub_strand_name="Reading syllables",
        grade="PP2",
        strand="reading",
        procedure_type=ProcedureType.SKILL_DRILL,
        learning_outcome="Learner blends consonant-vowel syllables fluently",
        steps=[
            TeachingStep("teacher_model", "teacher", "syllable_blending",
                        "Teacher: '/b/ /a/ → ba. /b/ /u/ → bu. Listen: ba, bu.'"),
            TeachingStep("student_practice", "student", "blend_drill",
                        "Teacher says sounds → student blends: /m/ /a/ → ma"),
            TeachingStep("teacher_feedback", "teacher", "correct_blending",
                        "If separates: 'Say it fast. mmm-aaa → ma.'",
                        correction_rule="continuous_sound_modeling"),
            TeachingStep("student_practice", "student", "read_syllable_cards",
                        "Student reads: ba, bu, da, du, ma, mu, pa, pu, ta, tu"),
            TeachingStep("check_mastery", "teacher", "assess_syllable_fluency",
                        "Student reads 20 syllables in 30 seconds with 90% accuracy",
                        success_criteria="20 syllables/30sec @ 90% accuracy, 2 sessions"),
        ],
        mastery_criteria="reads 20 CV syllables in 30 seconds at 90% accuracy",
        prerequisites=["PP2:2.2.3"]
    ),

    TeachingProcedure(
        sub_strand_code="4.2.2",
        sub_strand_name="Letter-sound correspondence",
        grade="PP2",
        strand="reading",
        procedure_type=ProcedureType.SKILL_DRILL,
        learning_outcome="Learner matches all 26 sounds to letters bidirectionally",
        steps=[
            TeachingStep("teacher_model", "teacher", "sound_to_letter",
                        "Teacher: '/s/ → S. /t/ → T. Listen and point.'"),
            TeachingStep("student_practice", "student", "sound_letter_match",
                        "Teacher says sound → student points to letter card"),
            TeachingStep("teacher_feedback", "teacher", "discriminate_confusables",
                        "If /b/ /d/ confusion: '/b/ lips together. /d/ tongue up.'"),
            TeachingStep("student_practice", "student", "letter_sound_match",
                        "Student sees letter → says sound"),
            TeachingStep("check_mastery", "teacher", "assess_bidirectional",
                        "Student: 26/26 sound→letter AND 26/26 letter→sound",
                        success_criteria="52/52 bidirectional matches, 2 sessions"),
        ],
        mastery_criteria="bidirectional letter-sound mastery: 52/52 matches",
        prerequisites=["PP2:2.2.3"]
    ),
]


# ============================================================
# G1 Procedures
# ============================================================

G1_PROCEDURES = [
    TeachingProcedure(
        sub_strand_code="1.1",
        sub_strand_name="Pronunciation and vocabulary",
        grade="G1",
        strand="listening_speaking",
        procedure_type=ProcedureType.SKILL_DRILL,
        learning_outcome="Learner pronounces target sounds and uses theme vocabulary accurately",
        steps=[
            TeachingStep("teacher_model", "teacher", "sound_vocab_intro",
                        "Teacher: '/a/ /a/ apple. /b/ /b/ ball. Family: mother, father, sister.'"),
            TeachingStep("student_practice", "student", "choral_drill",
                        "Class repeats: /a/ apple, /b/ ball, mother, father..."),
            TeachingStep("student_practice", "student", "individual_drill",
                        "Each student: 5 sounds + 5 vocab words"),
            TeachingStep("teacher_feedback", "teacher", "correct_pronunciation",
                        "If /f/ for /v/: 'Bite lip. VVVvan. You try.'",
                        correction_rule="mouth_shape_contrast"),
            TeachingStep("check_mastery", "teacher", "assess_pronunciation_vocab",
                        "Student: 20/20 sounds + 30/30 theme words correct",
                        success_criteria="50/50 items correct across themes"),
        ],
        mastery_criteria="pronounces 20 target sounds + 30 theme vocabulary words accurately",
        prerequisites=[]
    ),

    TeachingProcedure(
        sub_strand_code="2.1",
        sub_strand_name="Pre-reading",
        grade="G1",
        strand="reading",
        procedure_type=ProcedureType.GUIDED_DISCOVERY,
        learning_outcome="Learner demonstrates book concepts and print awareness for reading",
        steps=[
            TeachingStep("teacher_model", "teacher", "book_concepts",
                        "Teacher: 'Cover, title, author, illustrator. Front to back.'"),
            TeachingStep("student_practice", "student", "book_walk",
                        "Student: identifies parts, predicts story from pictures"),
            TeachingStep("teacher_model", "teacher", "print_concepts",
                        "Teacher: 'Words are separated. Sentences end with marks.'"),
            TeachingStep("student_practice", "student", "concepts_of_print",
                        "Student: points to word, letter, space, period, question mark"),
            TeachingStep("check_mastery", "teacher", "assess_print_concepts",
                        "Student identifies 8/8 concepts: word, letter, space, period, etc.",
                        success_criteria="8/8 concepts demonstrated independently"),
        ],
        mastery_criteria="demonstrates 8/8 concepts of print independently",
        prerequisites=["PP2:1.3.1"]
    ),

    TeachingProcedure(
        sub_strand_code="2.2",
        sub_strand_name="Word Reading",
        grade="G1",
        strand="reading",
        procedure_type=ProcedureType.SKILL_DRILL,
        learning_outcome="Learner decodes CVC words and high-frequency words automatically",
        steps=[
            TeachingStep("teacher_model", "teacher", "cvc_blending",
                        "Teacher: '/c/ /a/ /t/ → cat. /d/ /o/ /g/ → dog.'"),
            TeachingStep("student_practice", "student", "cvc_word_cards",
                        "Student reads: cat, dog, mat, hat, bat, rat, sun, fun, run"),
            TeachingStep("teacher_feedback", "teacher", "correct_blending",
                        "If /c/ /at/: 'Say all three. /c/ /a/ /t/ → cat.'",
                        correction_rule="segment_then_blend"),
            TeachingStep("student_practice", "student", "hfw_recognition",
                        "Student reads: the, and, is, to, a, in, it, you, that, he"),
            TeachingStep("check_mastery", "teacher", "assess_word_reading",
                        "Student reads 30 CVC + 20 HFW in 60 seconds at 95% accuracy",
                        success_criteria="50 words/min @ 95% accuracy"),
        ],
        mastery_criteria="reads 30 CVC + 20 high-frequency words at 50 wpm, 95% accuracy",
        prerequisites=["PP2:3.2.2"]
    ),

    TeachingProcedure(
        sub_strand_code="3.1",
        sub_strand_name="Word classes (implicit)",
        grade="G1",
        strand="language_use",
        procedure_type=ProcedureType.CONCEPT_FORMATION,
        learning_outcome="Learner implicitly distinguishes nouns, verbs, adjectives through use",
        steps=[
            TeachingStep("teacher_model", "teacher", "naming_words",
                        "Teacher holds apple: 'This is an apple. Apple names a thing.'"),
            TeachingStep("student_practice", "student", "sort_naming_words",
                        "Student sorts pictures: things (nouns) vs actions (verbs)"),
            TeachingStep("teacher_model", "teacher", "action_words",
                        "Teacher jumps: 'I jump. Jump is what I do.'"),
            TeachingStep("student_practice", "student", "identify_actions",
                        "Teacher acts → student says verb: jump, run, eat, sleep"),
            TeachingStep("teacher_model", "teacher", "describing_words",
                        "Teacher shows red ball: 'Red tells about ball. Red describes.'"),
            TeachingStep("student_practice", "student", "add_descriptions",
                        "Student: 'Big dog. Red ball. Happy girl.'"),
            TeachingStep("check_mastery", "teacher", "assess_implicit_grammar",
                        "Student sorts 15 words into noun/verb/adjective implicitly",
                        success_criteria="12/15 correct sort without terminology"),
        ],
        mastery_criteria="implicitly categorizes words as naming/action/describing (12/15)",
        prerequisites=["G1:2.2"]
    ),

    TeachingProcedure(
        sub_strand_code="4.2",
        sub_strand_name="Handwriting",
        grade="G1",
        strand="writing",
        procedure_type=ProcedureType.MODEL_PRACTICE,
        learning_outcome="Learner forms letters legibly with correct size, spacing, and alignment",
        steps=[
            TeachingStep("teacher_model", "teacher", "letter_formation_review",
                        "Teacher models a-z on lines: 'Tall letters touch top. Short stay middle.'"),
            TeachingStep("student_practice", "student", "trace_then_write",
                        "Student traces a-z, then writes independently on lines"),
            TeachingStep("teacher_feedback", "teacher", "correct_sizing",
                        "If 'a' touches top: 'Small letters live in the middle. Watch.'",
                        correction_rule="line_awareness_modeling"),
            TeachingStep("student_practice", "student", "word_spacing",
                        "Student writes: 'I see a cat.' Focus: finger space between words"),
            TeachingStep("check_mastery", "teacher", "assess_handwriting",
                        "Student writes sentence: legible letters, proper size, finger spaces",
                        success_criteria="3/3 sentences: legible, sized, spaced"),
        ],
        mastery_criteria="writes 3 sentences with legible letters, correct size, finger spaces",
        prerequisites=["PP2:2.3.1"]
    ),

    TeachingProcedure(
        sub_strand_code="4.5",
        sub_strand_name="Guided Writing",
        grade="G1",
        strand="writing",
        procedure_type=ProcedureType.SCAFFOLDED_PRODUCTION,
        learning_outcome="Learner writes simple sentences with teacher support",
        steps=[
            TeachingStep("teacher_model", "teacher", "sentence_frame",
                        "Teacher: 'I like ___.' Writes: 'I like apples.'"),
            TeachingStep("student_practice", "student", "complete_frame",
                        "Student completes: 'I like ___.' (apples, bananas, mangoes)"),
            TeachingStep("teacher_model", "teacher", "expand_sentence",
                        "Teacher: 'I like red apples.' Adds adjective."),
            TeachingStep("student_practice", "student", "write_own",
                        "Student writes 2 sentences: 'I like ___. It is ___.'"),
            TeachingStep("teacher_feedback", "teacher", "check_conventions",
                        "Capital first? Period end? Finger spaces?",
                        correction_rule="self_check_checklist"),
            TeachingStep("check_mastery", "teacher", "assess_guided_writing",
                        "Student writes 3 sentences independently with capital, period, spaces",
                        success_criteria="3 sentences: capital, period, spaces, readable"),
        ],
        mastery_criteria="writes 3 sentences independently with capital, period, finger spaces",
        prerequisites=["G1:4.2"]
    ),
]


# ============================================================
# G2 Procedures
# ============================================================

G2_PROCEDURES = [
    TeachingProcedure(
        sub_strand_code="1.1",
        sub_strand_name="Pronunciation and vocabulary (blends, digraphs)",
        grade="G2",
        strand="listening_speaking",
        procedure_type=ProcedureType.SKILL_DRILL,
        learning_outcome="Learner pronounces consonant blends and digraphs accurately in words",
        steps=[
            TeachingStep("teacher_model", "teacher", "blend_intro",
                        "Teacher: '/s/ /t/ → st. Stop. Student: st-op. /b/ /l/ → bl. Blue.'"),
            TeachingStep("student_practice", "student", "blend_drill",
                        "Flashcards: st, bl, cl, fl, gr, pr, tr, sh, ch, th, wh"),
            TeachingStep("teacher_feedback", "teacher", "correct_blend",
                        "If 's-top': 'Blend it. sss-top → stop.'",
                        correction_rule="continuous_blend_modeling"),
            TeachingStep("student_practice", "student", "word_reading",
                        "Student reads: stop, blue, clap, fish, ship, thin, when"),
            TeachingStep("check_mastery", "teacher", "assess_blend_mastery",
                        "Student reads 30 blend/digraph words at 95% accuracy",
                        success_criteria="30/30 words correct, 2 sessions"),
        ],
        mastery_criteria="reads 30 words with blends/digraphs at 95% accuracy",
        prerequisites=["G1:2.2"]
    ),

    TeachingProcedure(
        sub_strand_code="2.1",
        sub_strand_name="Fluency (speed, expression, accuracy)",
        grade="G2",
        strand="reading",
        procedure_type=ProcedureType.SKILL_DRILL,
        learning_outcome="Learner reads grade-level text at 60 wpm with 95% accuracy and expression",
        steps=[
            TeachingStep("teacher_model", "teacher", "fluent_reading",
                        "Teacher reads passage: appropriate pace, pauses at commas, expression"),
            TeachingStep("student_practice", "student", "repeated_reading",
                        "Student reads same passage 3x: 1st decode, 2nd smooth, 3rd express"),
            TeachingStep("teacher_feedback", "teacher", "coach_fluency",
                        "If monotone: 'Listen to my voice go up and down. You try.'",
                        correction_rule="prosody_modeling"),
            TeachingStep("student_practice", "student", "timed_reading",
                        "Student reads new passage 1 minute: target 60 wpm"),
            TeachingStep("check_mastery", "teacher", "assess_fluency",
                        "Cold read: 60 wpm, 95% accuracy, appropriate expression",
                        success_criteria="60 wpm @ 95% acc + expression, 2 passages"),
        ],
        mastery_criteria="reads unfamiliar text at 60 wpm, 95% accuracy, with expression",
        prerequisites=["G1:2.2"]
    ),

    TeachingProcedure(
        sub_strand_code="3.1",
        sub_strand_name="Verbs (to be, to do, to have)",
        grade="G2",
        strand="language_use",
        procedure_type=ProcedureType.CONCEPT_FORMATION,
        learning_outcome="Learner uses be, do, have correctly in present and past",
        steps=[
            TeachingStep("teacher_model", "teacher", "be_present",
                        "Teacher: 'I am happy. She is sad. They are playing.'"),
            TeachingStep("student_practice", "student", "be_drill",
                        "Student completes: I __, You __, He __, We __, They __"),
            TeachingStep("teacher_model", "teacher", "be_past",
                        "Teacher: 'Yesterday I was happy. She was sad.'"),
            TeachingStep("student_practice", "student", "be_past_drill",
                        "Student: Today I am. Yesterday I was. Today they are. Yesterday they were."),
            TeachingStep("teacher_model", "teacher", "do_have",
                        "Teacher: 'I do homework. She does homework. I have a book. He has a pen.'"),
            TeachingStep("student_practice", "student", "do_have_practice",
                        "Student completes sentences with do/does/did, have/has/had"),
            TeachingStep("check_mastery", "teacher", "assess_verb_mastery",
                        "Student uses be/do/have correctly in 20 sentences (present+past)",
                        success_criteria="18/20 correct across tenses"),
        ],
        mastery_criteria="uses be/do/have correctly in present and past across 20 sentences",
        prerequisites=["G1:3.1"]
    ),

    TeachingProcedure(
        sub_strand_code="3.2",
        sub_strand_name="Articles (a, an, the)",
        grade="G2",
        strand="language_use",
        procedure_type=ProcedureType.CONCEPT_FORMATION,
        learning_outcome="Learner uses articles a, an, the correctly with nouns",
        steps=[
            TeachingStep("teacher_model", "teacher", "indefinite_articles",
                        "Teacher: 'Use a before consonant sounds: a cat. Use an before vowel sounds: an apple.'"),
            TeachingStep("student_practice", "student", "a_an_drill",
                        "Student completes: __ dog, __ egg, __ book, __ orange"),
            TeachingStep("teacher_feedback", "teacher", "correct_a_an",
                        "If 'a apple': 'Apple starts with vowel. Say an apple.'",
                        correction_rule="vowel_sound_check"),
            TeachingStep("teacher_model", "teacher", "definite_article",
                        "Teacher: 'Use the for specific things: The cat (we know which one).'"),
            TeachingStep("student_practice", "student", "the_usage",
                        "Student: 'I see a dog. The dog is black.'"),
            TeachingStep("check_mastery", "teacher", "assess_articles",
                        "Student uses a/an/the correctly in 15 sentences",
                        success_criteria="13/15 correct"),
        ],
        mastery_criteria="uses a/an/the correctly with 85% accuracy in context",
        prerequisites=["G2:3.1"]
    ),

    TeachingProcedure(
        sub_strand_code="3.3",
        sub_strand_name="Determiners and Quantifiers (some, any, much, many, few, little)",
        grade="G2",
        strand="language_use",
        procedure_type=ProcedureType.CONCEPT_FORMATION,
        learning_outcome="Learner uses basic determiners and quantifiers with countable/uncountable nouns",
        steps=[
            TeachingStep("teacher_model", "teacher", "countable_vs_uncountable",
                        "Teacher: 'Countable: apples, books (you can count). Uncountable: water, rice (you cannot count).'"),
            TeachingStep("student_practice", "student", "sort_nouns",
                        "Student sorts: apple/carrot/book = countable; water/rice/sugar = uncountable"),
            TeachingStep("teacher_model", "teacher", "quantifiers",
                        "Teacher: 'Countable: many, few, a few. Uncountable: much, little, a little. Both: some, any.'"),
            TeachingStep("student_practice", "student", "quantifier_drill",
                        "Student completes: __ apples (many), __ water (much), __ books (some)"),
            TeachingStep("teacher_feedback", "teacher", "correct_quantifier",
                        "If 'much apples': 'Apples are countable. Say many apples.'",
                        correction_rule="countable_uncountable_reminder"),
            TeachingStep("check_mastery", "teacher", "assess_quantifiers",
                        "Student uses many/much/few/little/some/any correctly in 12 sentences",
                        success_criteria="10/12 correct"),
        ],
        mastery_criteria="uses basic quantifiers correctly with countable/uncountable nouns (85% accuracy)",
        prerequisites=["G2:3.1", "G2:3.2"]
    ),

    TeachingProcedure(
        sub_strand_code="4.1",
        sub_strand_name="Handwriting (legibility, descenders)",
        grade="G2",
        strand="writing",
        procedure_type=ProcedureType.MODEL_PRACTICE,
        learning_outcome="Learner writes with consistent letter formation including descenders",
        steps=[
            TeachingStep("teacher_model", "teacher", "descender_letters",
                        "Teacher: 'g, j, p, q, y go below the line. Watch: g.'"),
            TeachingStep("student_practice", "student", "descender_practice",
                        "Student writes: g, j, p, q, y on lines with descenders below"),
            TeachingStep("teacher_feedback", "teacher", "correct_descender",
                        "If 'p' on line: 'Tail goes down. p has a tail.'",
                        correction_rule="visual_tail_reference"),
            TeachingStep("student_practice", "student", "words_with_descenders",
                        "Student writes: pig, jump, dog, play, yes"),
            TeachingStep("check_mastery", "teacher", "assess_descenders",
                        "Student writes 10 words with descenders correctly positioned",
                        success_criteria="10/10 words: descenders below line, consistent size"),
        ],
        mastery_criteria="writes 10 words with correct descenders below line",
        prerequisites=["G1:4.2"]
    ),
]


# ============================================================
# G3 Procedures
# ============================================================

G3_PROCEDURES = [
    TeachingProcedure(
        sub_strand_code="2.1",
        sub_strand_name="Fluency (grade-level texts, expression)",
        grade="G3",
        strand="reading",
        procedure_type=ProcedureType.SKILL_DRILL,
        learning_outcome="Learner reads grade-level text at 90 wpm with 97% accuracy and expression",
        steps=[
            TeachingStep("teacher_model", "teacher", "expressive_reading",
                        "Teacher reads with character voices, pauses, emphasis"),
            TeachingStep("student_practice", "student", "partner_reading",
                        "Students read alternating paragraphs with expression"),
            TeachingStep("teacher_feedback", "teacher", "coach_prosody",
                        "If flat: 'Make your voice show the feeling. Excited? Scared?'",
                        correction_rule="emotional_prosody_cues"),
            TeachingStep("student_practice", "student", "timed_fluency",
                        "Student reads new passage 1 min: target 90 wpm"),
            TeachingStep("check_mastery", "teacher", "assess_fluency",
                        "Cold read: 90 wpm @ 97% acc + character expression",
                        success_criteria="90 wpm @ 97% + expression, 2 passages"),
        ],
        mastery_criteria="reads unfamiliar text at 90 wpm, 97% accuracy, with character expression",
        prerequisites=["G2:2.1"]
    ),

    TeachingProcedure(
        sub_strand_code="3.2",
        sub_strand_name="Parts of speech (nouns, verbs, adjectives, adverbs)",
        grade="G3",
        strand="language_use",
        procedure_type=ProcedureType.CONCEPT_FORMATION,
        learning_outcome="Learner identifies and uses nouns, verbs, adjectives, adverbs explicitly",
        steps=[
            TeachingStep("teacher_model", "teacher", "explicit_nouns",
                        "Teacher: 'Nouns name people, places, things. Dog, Nairobi, happiness.'"),
            TeachingStep("student_practice", "student", "noun_hunt",
                        "Student finds 5 nouns in text: person, place, thing, idea"),
            TeachingStep("teacher_model", "teacher", "explicit_verbs",
                        "Teacher: 'Verbs show action or state. Run, think, is, are.'"),
            TeachingStep("student_practice", "student", "verb_identification",
                        "Student circles verbs in 5 sentences"),
            TeachingStep("teacher_model", "teacher", "explicit_adjectives",
                        "Teacher: 'Adjectives describe nouns. Big, red, happy, three.'"),
            TeachingStep("student_practice", "student", "adjective_expansion",
                        "Student adds adjectives: 'The ___ dog barked.'"),
            TeachingStep("teacher_model", "teacher", "explicit_adverbs",
                        "Teacher: 'Adverbs tell how/when/where. Quickly, yesterday, here.'"),
            TeachingStep("student_practice", "student", "adverb_placement",
                        "Student adds adverbs: 'He ran ___.' → 'He ran quickly.'"),
            TeachingStep("check_mastery", "teacher", "assess_pos_mastery",
                        "Student identifies POS in 20-word passage: 18/20 correct",
                        success_criteria="18/20 correct across all 4 POS"),
        ],
        mastery_criteria="identifies nouns, verbs, adjectives, adverbs in text (18/20)",
        prerequisites=["G2:3.1"]
    ),

    TeachingProcedure(
        sub_strand_code="3.3",
        sub_strand_name="Modal Verbs (can, could, should, must, might, ought to)",
        grade="G3",
        strand="language_use",
        procedure_type=ProcedureType.CONCEPT_FORMATION,
        learning_outcome="Learner uses modal verbs for ability, obligation, advice, possibility",
        steps=[
            TeachingStep("teacher_model", "teacher", "can_could",
                        "Teacher: 'Can = ability now. Could = past ability or polite request. I can swim. Could you help?'"),
            TeachingStep("student_practice", "student", "can_could_drill",
                        "Student completes: I __ swim. __ you help me? When young, I __ run fast."),
            TeachingStep("teacher_model", "teacher", "must_should",
                        "Teacher: 'Must = strong obligation. Should = advice. You must wear uniform. You should eat vegetables.'"),
            TeachingStep("student_practice", "student", "must_should_drill",
                        "Student: You __ wear a helmet. You __ eat more fruit. I __ do homework."),
            TeachingStep("teacher_model", "teacher", "might",
                        "Teacher: 'Might = possibility. It might rain. She might come.'"),
            TeachingStep("student_practice", "student", "might_drill",
                        "Student: It __ rain tomorrow. He __ be late."),
            TeachingStep("check_mastery", "teacher", "assess_modals",
                        "Student uses can/could/must/should/might correctly in 15 sentences",
                        success_criteria="12/15 correct"),
        ],
        mastery_criteria="uses can/could/should/must/might appropriately for ability/obligation/advice/possibility",
        prerequisites=["G3:3.2"]
    ),

    TeachingProcedure(
        sub_strand_code="4.4",
        sub_strand_name="Paragraph writing (topic sentence, supporting details)",
        grade="G3",
        strand="writing",
        procedure_type=ProcedureType.SCAFFOLDED_PRODUCTION,
        learning_outcome="Learner writes a coherent paragraph with topic sentence and details",
        steps=[
            TeachingStep("teacher_model", "teacher", "paragraph_structure",
                        "Teacher: 'Topic sentence tells main idea. Details support it.'"),
            TeachingStep("student_practice", "student", "identify_parts",
                        "Student reads paragraph: underlines topic sentence, circles details"),
            TeachingStep("teacher_model", "teacher", "write_paragraph",
                        "Teacher thinks aloud: 'My pet is a cat. (topic) It is black. (detail) It sleeps. (detail) I love it. (closing)'"),
            TeachingStep("student_practice", "student", "guided_paragraph",
                        "Student uses frame: 'My ___ is a ___. It is ___. It can ___. I like it.'"),
            TeachingStep("student_practice", "student", "independent_paragraph",
                        "Student writes own paragraph: topic + 3 details + closing"),
            TeachingStep("teacher_feedback", "teacher", "check_coherence",
                        "Check: topic sentence? 3 details? Closing? Conventions?",
                        correction_rule="peer_then_teacher_review"),
            TeachingStep("check_mastery", "teacher", "assess_paragraph",
                        "Student writes paragraph: topic + 3 details + closing + conventions",
                        success_criteria="5-sentence paragraph: topic, 3 details, closing, readable"),
        ],
        mastery_criteria="writes 5-sentence paragraph: topic sentence, 3 supporting details, closing, correct conventions",
        prerequisites=["G2:4.5"]
    ),
]


# ============================================================
# G4 Procedures (Upper Primary)
# ============================================================

G4_PROCEDURES = [
    # ===== LISTENING & SPEAKING =====
    TeachingProcedure(
        sub_strand_code="1.1",
        sub_strand_name="Pronunciation and vocabulary",
        grade="G4",
        strand="listening_speaking",
        procedure_type=ProcedureType.SKILL_DRILL,
        learning_outcome="Learner pronounces multisyllabic words and uses theme vocabulary precisely",
        steps=[
            TeachingStep("teacher_model", "teacher", "multisyllabic_words",
                        "Teacher: 'En-vi-ron-ment. Tech-no-lo-gy. Clap syllables.'"),
            TeachingStep("student_practice", "student", "syllable_drill",
                        "Student claps and says: pho-to-graph, com-mu-ni-ty, trans-port"),
            TeachingStep("teacher_feedback", "teacher", "stress_correction",
                        "If 'PHO-to-graph': 'Pho-TO-graph. Middle loud.'",
                        correction_rule="stress_pattern_modeling"),
            TeachingStep("student_practice", "student", "vocab_in_context",
                        "Student uses 10 theme words in sentences"),
            TeachingStep("check_mastery", "teacher", "assess_pronunciation",
                        "Student pronounces 20 multisyllabic words + uses 30 vocab correctly",
                        success_criteria="50/50 items correct"),
        ],
        mastery_criteria="pronounces 20 multisyllabic words + uses 30 theme vocabulary words accurately",
        prerequisites=["G3:1.1"]
    ),

    # ===== READING =====
    TeachingProcedure(
        sub_strand_code="2.1",
        sub_strand_name="Extensive reading",
        grade="G4",
        strand="reading",
        procedure_type=ProcedureType.SKILL_DRILL,
        learning_outcome="Learner reads a variety of texts independently for pleasure and information",
        steps=[
            TeachingStep("teacher_model", "teacher", "book_selection",
                        "Teacher: 'Choose a book at your level. Read the blurb. Look at pictures.'"),
            TeachingStep("student_practice", "student", "independent_reading",
                        "Student reads self-selected book for 20 minutes daily"),
            TeachingStep("teacher_model", "teacher", "reading_log",
                        "Teacher: 'Record: title, author, date, pages read, favorite part.'"),
            TeachingStep("student_practice", "student", "reading_response",
                        "Student writes: main idea, favorite character, new word learned"),
            TeachingStep("check_mastery", "teacher", "assess_extensive_reading",
                        "Student reads 6+ books per term, completes logs, retells stories",
                        success_criteria="6+ books/term, complete logs"),
        ],
        mastery_criteria="reads 6+ books per term independently with comprehension",
        prerequisites=["G3:2.1"]
    ),

    TeachingProcedure(
        sub_strand_code="2.2",
        sub_strand_name="Intensive reading",
        grade="G4",
        strand="reading",
        procedure_type=ProcedureType.GUIDED_DISCOVERY,
        learning_outcome="Learner reads texts closely for detail, inference, and vocabulary",
        steps=[
            TeachingStep("teacher_model", "teacher", "close_reading",
                        "Teacher guides reading of a short text. Student: Underline new words."),
            TeachingStep("student_practice", "student", "text_annotation",
                        "Student: underlines key words, circles unknown words, writes margin notes"),
            TeachingStep("teacher_model", "teacher", "comprehension_questions",
                        "Teacher asks comprehension questions after each paragraph"),
            TeachingStep("student_practice", "student", "answer_questions",
                        "Student answers: literal, inferential, evaluative questions"),
            TeachingStep("teacher_feedback", "teacher", "vocab_in_context",
                        "Teacher: 'Use context clues for unknown words. Analyze word parts.'"),
            TeachingStep("check_mastery", "teacher", "assess_intensive_reading",
                        "Student analyzes text: main idea + 3 evidence + 2 inferences + 3 vocab",
                        success_criteria="accurate analysis with text evidence"),
        ],
        mastery_criteria="analyzes texts for main idea, evidence, inferences, and vocabulary in context",
        prerequisites=["G3:2.1"]
    ),

    TeachingProcedure(
        sub_strand_code="2.3",
        sub_strand_name="Fluency",
        grade="G4",
        strand="reading",
        procedure_type=ProcedureType.SKILL_DRILL,
        learning_outcome="Learner reads grade-level text at 80 wpm with 95% accuracy and expression",
        steps=[
            TeachingStep("teacher_model", "teacher", "fluent_reading",
                        "Teacher reads with phrasing, appropriate pace, expression"),
            TeachingStep("student_practice", "student", "repeated_reading",
                        "Student reads same text 3x: 1st decode, 2nd smooth, 3rd express"),
            TeachingStep("teacher_feedback", "teacher", "coach_fluency",
                        "If monotone: 'Listen to my voice go up and down. You try.'",
                        correction_rule="prosody_modeling"),
            TeachingStep("student_practice", "student", "timed_reading",
                        "Student reads new passage 1 min: target 80 wpm"),
            TeachingStep("check_mastery", "teacher", "assess_fluency",
                        "Cold read: 80 wpm @ 95% acc + expression",
                        success_criteria="80 wpm @ 95% acc + expression, 2 passages"),
        ],
        mastery_criteria="reads unfamiliar text at 80 wpm, 95% accuracy, with expression",
        prerequisites=["G3:2.1"]
    ),

    # ===== LANGUAGE USE =====
    TeachingProcedure(
        sub_strand_code="3.1",
        sub_strand_name="Word classes",
        grade="G4",
        strand="language_use",
        procedure_type=ProcedureType.CONCEPT_FORMATION,
        learning_outcome="Learner identifies and uses nouns, verbs, adjectives, adverbs, pronouns, prepositions, conjunctions explicitly",
        steps=[
            TeachingStep("teacher_model", "teacher", "explicit_nouns",
                        "Teacher: 'Nouns name people (teacher), places (school), things (book), ideas (happiness).'"),
            TeachingStep("student_practice", "student", "noun_classification",
                        "Student sorts: common/proper, concrete/abstract, countable/uncountable"),
            TeachingStep("teacher_model", "teacher", "explicit_verbs",
                        "Teacher: 'Verbs show action or state. Run, think, is, are. Tense shows time.'"),
            TeachingStep("student_practice", "student", "verb_identification",
                        "Student identifies verbs + tense in 10 sentences"),
            TeachingStep("teacher_model", "teacher", "adjectives_adverbs",
                        "Teacher: 'Adjectives describe nouns (big dog). Adverbs describe verbs (runs quickly).'"),
            TeachingStep("student_practice", "student", "adj_adv_sort",
                        "Student sorts: quickly (adv), happy (adj), slowly (adv), big (adj)"),
            TeachingStep("teacher_model", "teacher", "pronouns_prepositions_conjunctions",
                        "Teacher: 'Pronouns replace nouns. Prepositions show position. Conjunctions join.'"),
            TeachingStep("student_practice", "student", "pos_classification",
                        "Student classifies 20 words into all 7 word classes"),
            TeachingStep("check_mastery", "teacher", "assess_word_classes",
                        "Student identifies 7 word classes in 30-word passage: 25/28 correct",
                        success_criteria="25/28 correct across all word classes"),
        ],
        mastery_criteria="identifies all 7 word classes in context at 90% accuracy",
        prerequisites=["G3:3.2"]
    ),

    TeachingProcedure(
        sub_strand_code="3.2",
        sub_strand_name="Language patterns",
        grade="G4",
        strand="language_use",
        procedure_type=ProcedureType.CONCEPT_FORMATION,
        learning_outcome="Learner uses basic sentence patterns and transformations",
        steps=[
            TeachingStep("teacher_model", "teacher", "sentence_types",
                        "Teacher: 'Statement: The cat sleeps. Question: Does the cat sleep? Command: Sleep.'"),
            TeachingStep("student_practice", "student", "sentence_type_practice",
                        "Student converts: statement → question, statement → command"),
            TeachingStep("teacher_model", "teacher", "active_passive",
                        "Teacher: 'Active: The boy kicked the ball. Passive: The ball was kicked by the boy.'"),
            TeachingStep("student_practice", "student", "voice_transformation",
                        "Student transforms 10 active → passive sentences"),
            TeachingStep("teacher_model", "teacher", "direct_indirect_speech",
                        'Teacher: \'Direct: "I am happy." Indirect: He said he was happy.\''),
            TeachingStep("student_practice", "student", "speech_conversion",
                        "Student converts 5 direct → indirect sentences"),
            TeachingStep("check_mastery", "teacher", "assess_language_patterns",
                        "Student: 10 transformations (active/passive, direct/indirect, sentence types)",
                        success_criteria="8/10 transformations correct"),
        ],
        mastery_criteria="performs sentence transformations (active/passive, direct/indirect) at 80% accuracy",
        prerequisites=["G4:3.1"]
    ),

    # ===== WRITING =====
    TeachingProcedure(
        sub_strand_code="4.1",
        sub_strand_name="Creative writing",
        grade="G4",
        strand="writing",
        procedure_type=ProcedureType.SCAFFOLDED_PRODUCTION,
        learning_outcome="Learner writes imaginative narratives with characters, setting, and plot",
        steps=[
            TeachingStep("teacher_model", "teacher", "story_elements",
                        "Teacher: 'Story = characters + setting + problem + events + solution.'"),
            TeachingStep("student_practice", "student", "story_planning",
                        "Student uses story map: characters, setting, problem, events, solution"),
            TeachingStep("teacher_model", "teacher", "descriptive_language",
                        "Teacher: 'Show, don't tell. Instead of \"sad\", write \"tears rolled down her cheeks\".'"),
            TeachingStep("student_practice", "student", "draft_story",
                        "Student writes 3-paragraph story using plan"),
            TeachingStep("teacher_feedback", "teacher", "creative_feedback",
                        "Teacher: 'Great characters! Add more sensory details. Check paragraphing.'"),
            TeachingStep("student_practice", "student", "revise_edit",
                        "Student revises for sensory details, dialogue, paragraphing, conventions"),
            TeachingStep("check_mastery", "teacher", "assess_creative_writing",
                        "Student writes 3-paragraph story: characters, setting, problem, events, solution",
                        success_criteria="complete narrative with all story elements, legible"),
        ],
        mastery_criteria="writes 3-paragraph narrative with characters, setting, problem, events, solution",
        prerequisites=["G3:4.4"]
    ),

    TeachingProcedure(
        sub_strand_code="4.2",
        sub_strand_name="Functional writing",
        grade="G4",
        strand="writing",
        procedure_type=ProcedureType.SCAFFOLDED_PRODUCTION,
        learning_outcome="Learner writes practical texts for real-life purposes",
        steps=[
            TeachingStep("teacher_model", "teacher", "letter_format",
                        "Teacher: 'Formal letter: address, date, salutation, body, closing, signature.'"),
            TeachingStep("student_practice", "student", "formal_letter",
                        "Student writes: letter to headteacher requesting permission"),
            TeachingStep("teacher_model", "teacher", "instructions",
                        "Teacher: 'Instructions: title, materials, numbered steps, imperative verbs.'"),
            TeachingStep("student_practice", "student", "write_instructions",
                        "Student writes: how to make a sandwich / plant a seed"),
            TeachingStep("teacher_model", "teacher", "diary_entry",
                        "Teacher: 'Diary: date, dear diary, events, feelings, closing.'"),
            TeachingStep("student_practice", "student", "diary_practice",
                        "Student writes diary entry about a memorable day"),
            TeachingStep("check_mastery", "teacher", "assess_functional_writing",
                        "Student writes letter + instructions + diary entry with correct format",
                        success_criteria="3 functional texts with correct format"),
        ],
        mastery_criteria="writes 3 functional text types (letter, instructions, diary) with correct format",
        prerequisites=["G3:4.4"]
    ),

    TeachingProcedure(
        sub_strand_code="4.3",
        sub_strand_name="Mechanics of writing",
        grade="G4",
        strand="writing",
        procedure_type=ProcedureType.SKILL_DRILL,
        learning_outcome="Learner applies punctuation, capitalization, and spelling rules consistently",
        steps=[
            TeachingStep("teacher_model", "teacher", "punctuation_rules",
                        "Teacher: 'Commas in lists, after openers. Apostrophes for possession/contraction. Quotation marks for dialogue.'"),
            TeachingStep("student_practice", "student", "punctuation_practice",
                        "Student punctuates: 'my friends name is john he likes reading and swimming'"),
            TeachingStep("teacher_model", "teacher", "capitalization_rules",
                        "Teacher: 'Capitalize: first word, I, names, places, days, months, titles.'"),
            TeachingStep("student_practice", "student", "capitalization_practice",
                        "Student corrects: 'my friend john lives in nairobi. he goes to st mary school on mondays.'"),
            TeachingStep("teacher_model", "teacher", "spelling_rules",
                        "Teacher: 'i before e except after c. Drop e + ing. Double consonant: run → running.'"),
            TeachingStep("student_practice", "student", "spelling_practice",
                        "Student writes dictation: 20 words with rules"),
            TeachingStep("check_mastery", "teacher", "assess_mechanics",
                        "Student writes 3 paragraphs: correct punctuation, capitals, spelling",
                        success_criteria="3 paragraphs: correct punctuation, capitals, 95% spelling"),
        ],
        mastery_criteria="writes paragraph with correct punctuation, capitalization, 95% spelling",
        prerequisites=["G3:4.3"]
    ),

    TeachingProcedure(
        sub_strand_code="4.4",
        sub_strand_name="Guided compositions",
        grade="G4",
        strand="writing",
        procedure_type=ProcedureType.SCAFFOLDED_PRODUCTION,
        learning_outcome="Learner writes structured compositions with teacher guidance",
        steps=[
            TeachingStep("teacher_model", "teacher", "composition_frame",
                        "Teacher provides outline: title, intro (who/where/when), body (events), conclusion"),
            TeachingStep("student_practice", "student", "guided_composition",
                        "Student writes 3-paragraph composition using frame"),
            TeachingStep("teacher_model", "teacher", "argument_writing",
                        "Teacher: 'Write a persuasive paragraph with claim, evidence, reasoning.'"),
            TeachingStep("student_practice", "student", "guided_argument",
                        "Student writes persuasive paragraph with claim, evidence, reasoning"),
            TeachingStep("teacher_feedback", "teacher", "composition_feedback",
                        "Teacher: 'Clear structure? Evidence supports claim? Conventions correct?'"),
            TeachingStep("student_practice", "student", "independent_composition",
                        "Student writes independent composition: persuasive / informative / narrative"),
            TeachingStep("check_mastery", "teacher", "assess_guided_composition",
                        "Student writes 3 compositions independently with structure, vocabulary, conventions",
                        success_criteria="3 compositions: clear structure, varied vocab, correct conventions"),
        ],
        mastery_criteria="writes 3 guided compositions independently with structure and conventions",
        prerequisites=["G4:4.1"]
    ),
]


# ============================================================
# G5 Procedures
# ============================================================

G5_PROCEDURES = [
    TeachingProcedure(
        sub_strand_code="1.1",
        sub_strand_name="Pronunciation and vocabulary (advanced)",
        grade="G5",
        strand="listening_speaking",
        procedure_type=ProcedureType.SKILL_DRILL,
        learning_outcome="Learner pronounces complex words and uses academic vocabulary",
        steps=[
            TeachingStep("teacher_model", "teacher", "complex_words",
                        "Teacher: 'Photosynthesis. Responsibility. Entrepreneurship.'"),
            TeachingStep("student_practice", "student", "complex_word_drill",
                        "Student breaks into syllables, identifies stress"),
            TeachingStep("check_mastery", "teacher", "assess_advanced_pronunciation",
                        "Student pronounces 20 complex words + uses 30 academic words",
                        success_criteria="50/50 correct"),
        ],
        mastery_criteria="pronounces 20 complex words + uses 30 academic vocabulary words accurately",
        prerequisites=["G4:1.1"]
    ),

    # ===== READING =====
    TeachingProcedure(
        sub_strand_code="2.1",
        sub_strand_name="Extensive reading",
        grade="G5",
        strand="reading",
        procedure_type=ProcedureType.SKILL_DRILL,
        learning_outcome="Learner reads a variety of texts independently for pleasure and information",
        steps=[
            TeachingStep("teacher_model", "teacher", "book_selection_strategies",
                        "Teacher: 'Choose books at your level. Use blurb, cover, reviews to select.'"),
            TeachingStep("student_practice", "student", "independent_reading",
                        "Student reads self-selected books 20 min daily, maintains reading log"),
            TeachingStep("teacher_model", "teacher", "reading_response",
                        "Teacher: 'Write: summary, favorite character, theme, new vocabulary.'"),
            TeachingStep("student_practice", "student", "reading_response_journal",
                        "Student maintains journal: title, author, summary, opinion, new words"),
            TeachingStep("check_mastery", "teacher", "assess_extensive_reading",
                        "Student reads 8+ books/term, maintains detailed reading journal",
                        success_criteria="8+ books/term, complete journal entries"),
        ],
        mastery_criteria="reads 8+ books per term independently with detailed response journal",
        prerequisites=["G4:2.1"]
    ),

    TeachingProcedure(
        sub_strand_code="2.2",
        sub_strand_name="Intensive reading",
        grade="G5",
        strand="reading",
        procedure_type=ProcedureType.GUIDED_DISCOVERY,
        learning_outcome="Learner analyzes texts for deeper meaning, author's craft, and vocabulary in context",
        steps=[
            TeachingStep("teacher_model", "teacher", "close_reading",
                        "Teacher guides reading of a short text. Student: Underline new words."),
            TeachingStep("student_practice", "student", "text_analysis",
                        "Student: identifies main idea, supports with evidence, analyzes word choice"),
            TeachingStep("teacher_model", "teacher", "inference_questions",
                        "Teacher asks comprehension questions after each paragraph"),
            TeachingStep("student_practice", "student", "inference_practice",
                        "Student makes inferences supported by text evidence"),
            TeachingStep("teacher_feedback", "teacher", "vocab_in_context",
                        "Teacher: 'Use context clues. Analyze word parts (prefix/root/suffix).'"),
            TeachingStep("check_mastery", "teacher", "assess_intensive_reading",
                        "Student analyzes text: main idea + 3 evidence + 2 inferences + 3 vocab",
                        success_criteria="accurate analysis with text evidence"),
        ],
        mastery_criteria="analyzes texts for main idea, evidence, inferences, and vocabulary in context",
        prerequisites=["G4:2.2"]
    ),

    TeachingProcedure(
        sub_strand_code="2.3",
        sub_strand_name="Fluency",
        grade="G5",
        strand="reading",
        procedure_type=ProcedureType.SKILL_DRILL,
        learning_outcome="Learner reads grade-level text at 100 wpm with 96% accuracy and expression",
        steps=[
            TeachingStep("teacher_model", "teacher", "fluent_reading_model",
                        "Teacher reads with phrasing, appropriate pace, expression"),
            TeachingStep("student_practice", "student", "repeated_reading",
                        "Student reads same text 3x: 1st decode, 2nd smooth, 3rd express"),
            TeachingStep("teacher_feedback", "teacher", "prosody_coaching",
                        "If word-by-word: 'Read in phrases. Listen to my phrasing.'",
                        correction_rule="phrase_cued_modeling"),
            TeachingStep("student_practice", "student", "timed_reading",
                        "Student reads new passage 1 min: target 100 wpm"),
            TeachingStep("check_mastery", "teacher", "assess_fluency",
                        "Cold read: 100 wpm @ 96% acc + expression",
                        success_criteria="100 wpm @ 96% acc + expression, 2 passages"),
        ],
        mastery_criteria="reads unfamiliar text at 100 wpm, 96% accuracy, with expression",
        prerequisites=["G4:2.3"]
    ),

    # ===== LANGUAGE USE =====
    TeachingProcedure(
        sub_strand_code="3.1",
        sub_strand_name="Word classes (advanced)",
        grade="G5",
        strand="language_use",
        procedure_type=ProcedureType.CONCEPT_FORMATION,
        learning_outcome="Learner identifies and uses all word classes including advanced categories",
        steps=[
            TeachingStep("teacher_model", "teacher", "advanced_nouns",
                        "Teacher: 'Abstract nouns (happiness), collective (team), compound (toothbrush), gerund (reading).'"),
            TeachingStep("student_practice", "student", "noun_classification",
                        "Student classifies 20 nouns into categories"),
            TeachingStep("teacher_model", "teacher", "advanced_verbs",
                        "Teacher: 'Transitive (kick ball), intransitive (sleep), linking (seem), auxiliary (have been).'"),
            TeachingStep("student_practice", "student", "verb_classification",
                        "Student identifies verb types in 15 sentences"),
            TeachingStep("teacher_model", "teacher", "advanced_adjectives",
                        "Teacher: 'Proper (Kenyan), participial (boring/bored), compound (well-known).'"),
            TeachingStep("student_practice", "student", "adj_classification",
                        "Student classifies adjectives by type and position"),
            TeachingStep("teacher_model", "teacher", "advanced_adverbs",
                        "Teacher: 'Adverbs of manner (quickly), place (here), time (yesterday), degree (very), frequency (often).'"),
            TeachingStep("student_practice", "student", "adverb_classification",
                        "Student classifies adverbs by type in 10 sentences"),
            TeachingStep("teacher_model", "teacher", "prepositions_conjunctions_determiners",
                        "Teacher: 'Prepositions (in/on/at), coordinating (and/but), subordinating (because/although), determiners (a/the/some).'"),
            TeachingStep("student_practice", "student", "function_word_practice",
                        "Student identifies function words in text"),
            TeachingStep("check_mastery", "teacher", "assess_advanced_pos",
                        "Student classifies 30 words into all word classes with subcategories",
                        success_criteria="25/30 correct with subcategories"),
        ],
        mastery_criteria="identifies all word classes with subcategories in context (90% accuracy)",
        prerequisites=["G4:3.1"]
    ),

    TeachingProcedure(
        sub_strand_code="3.2",
        sub_strand_name="Language patterns (advanced)",
        grade="G5",
        strand="language_use",
        procedure_type=ProcedureType.CONCEPT_FORMATION,
        learning_outcome="Learner uses advanced sentence patterns including conditionals and relative clauses",
        steps=[
            TeachingStep("teacher_model", "teacher", "conditionals_1_2",
                        "Teacher: 'First conditional: If it rains, I will stay. Second: If I won, I would travel.'"),
            TeachingStep("student_practice", "student", "conditional_practice",
                        "Student writes 5 first + 5 second conditional sentences"),
            TeachingStep("teacher_model", "teacher", "relative_clauses",
                        "Teacher: 'Defining: The boy who won. Non-defining: My brother, who is tall, won.'"),
            TeachingStep("student_practice", "student", "relative_clause_practice",
                        "Student combines sentences using who/which/where/whose"),
            TeachingStep("teacher_model", "teacher", "reported_speech",
                        "Teacher: 'She said she was happy. He asked if I was coming.'"),
            TeachingStep("student_practice", "student", "reported_speech_practice",
                        "Student converts 10 direct → indirect speech sentences"),
            TeachingStep("check_mastery", "teacher", "assess_language_patterns",
                        "Student uses conditionals, relative clauses, reported speech correctly in 20 sentences",
                        success_criteria="16/20 correct"),
        ],
        mastery_criteria="uses conditionals, relative clauses, reported speech accurately (80%+)",
        prerequisites=["G4:3.2"]
    ),

    # --- Missing Grammar: Modal Verbs - G5 ---
    TeachingProcedure(
        sub_strand_code="3.3",
        sub_strand_name="Modal Verbs (can, could, should, must, might, ought to)",
        grade="G5",
        strand="language_use",
        procedure_type=ProcedureType.CONCEPT_FORMATION,
        learning_outcome="Learner uses modal verbs for ability, obligation, advice, possibility",
        steps=[
            TeachingStep("teacher_model", "teacher", "can_could",
                        "Teacher: 'Can = ability now. Could = past ability or polite request. I can swim. Could you help?'"),
            TeachingStep("student_practice", "student", "can_could_drill",
                        "Student completes: I __ swim. __ you help me? When young, I __ run fast."),
            TeachingStep("teacher_model", "teacher", "must_should",
                        "Teacher: 'Must = strong obligation. Should = advice. You must wear uniform. You should eat vegetables.'"),
            TeachingStep("student_practice", "student", "must_should_drill",
                        "Student: You __ wear a helmet. You __ eat more fruit. I __ do homework."),
            TeachingStep("teacher_model", "teacher", "might",
                        "Teacher: 'Might = possibility. It might rain. She might come.'"),
            TeachingStep("student_practice", "student", "might_drill",
                        "Student: It __ rain tomorrow. He __ be late."),
            TeachingStep("check_mastery", "teacher", "assess_modals",
                        "Student uses can/could/must/should/might correctly in 15 sentences",
                        success_criteria="12/15 correct"),
        ],
        mastery_criteria="uses can/could/should/must/might appropriately for ability/obligation/advice/possibility",
        prerequisites=["G5:3.1"]
    ),

    # ===== WRITING =====
    TeachingProcedure(
        sub_strand_code="4.1",
        sub_strand_name="Creative writing (advanced)",
        grade="G5",
        strand="writing",
        procedure_type=ProcedureType.SCAFFOLDED_PRODUCTION,
        learning_outcome="Learner writes developed narratives with dialogue, description, and character development",
        steps=[
            TeachingStep("teacher_model", "teacher", "narrative_techniques",
                        "Teacher: 'Dialogue reveals character. Show feelings through action. Vary sentence openers.'"),
            TeachingStep("student_practice", "student", "dialogue_practice",
                        "Student writes conversation between 2 characters with correct punctuation"),
            TeachingStep("teacher_model", "teacher", "show_dont_tell",
                        "Teacher: 'Tell: He was angry. Show: His fists clenched. His voice shook.'"),
            TeachingStep("student_practice", "student", "show_dont_tell_practice",
                        "Student rewrites 5 telling sentences as showing"),
            TeachingStep("student_practice", "student", "draft_narrative",
                        "Student writes 4-paragraph story with dialogue, description, clear plot"),
            TeachingStep("teacher_feedback", "teacher", "creative_feedback",
                        "Teacher: 'Great dialogue! More sensory details. Check paragraphing.'"),
            TeachingStep("student_practice", "student", "revise_edit",
                        "Student revises for dialogue, sensory details, paragraphing, conventions"),
            TeachingStep("check_mastery", "teacher", "assess_creative_writing",
                        "Student writes 4-paragraph narrative with dialogue, description, clear plot",
                        success_criteria="complete narrative: dialogue, description, plot, conventions"),
        ],
        mastery_criteria="writes developed narrative with dialogue, sensory details, clear plot structure",
        prerequisites=["G4:4.1"]
    ),

    TeachingProcedure(
        sub_strand_code="4.2",
        sub_strand_name="Functional writing (advanced)",
        grade="G5",
        strand="writing",
        procedure_type=ProcedureType.SCAFFOLDED_PRODUCTION,
        learning_outcome="Learner writes formal letters, reports, and explanations with appropriate format",
        steps=[
            TeachingStep("teacher_model", "teacher", "formal_letter_advanced",
                        "Teacher: 'Formal letter of complaint. Include address, date, salutation.'"),
            TeachingStep("student_practice", "student", "formal_letter_practice",
                        "Student writes: letter to MP about community issue"),
            TeachingStep("teacher_model", "teacher", "report_writing",
                        "Teacher: 'Report: title, introduction, findings (headings), conclusion, recommendations.'"),
            TeachingStep("student_practice", "student", "report_writing",
                        "Student writes a report on a school event with headings"),
            TeachingStep("teacher_model", "teacher", "guided_composition",
                        "Teacher: 'Write a 5-paragraph essay with thesis, 3 body paragraphs, conclusion.'"),
            TeachingStep("student_practice", "student", "guided_essay",
                        "Student writes 5-paragraph essay using graphic organizer"),
            TeachingStep("check_mastery", "teacher", "assess_functional_writing",
                        "Student writes formal letter + report + 5-paragraph essay with correct format",
                        success_criteria="3 functional texts: correct format, structure, language"),
        ],
        mastery_criteria="writes formal letter, report, and 5-paragraph essay with correct format",
        prerequisites=["G4:4.2"]
    ),

    TeachingProcedure(
        sub_strand_code="4.3",
        sub_strand_name="Mechanics of writing (advanced)",
        grade="G5",
        strand="writing",
        procedure_type=ProcedureType.SKILL_DRILL,
        learning_outcome="Learner applies advanced punctuation, paragraphing, and spelling conventions",
        steps=[
            TeachingStep("teacher_model", "teacher", "advanced_punctuation",
                        "Teacher: 'Semicolons for related independent clauses. Colons for lists/explanation. Dashes for emphasis.'"),
            TeachingStep("student_practice", "student", "punctuation_application",
                        "Student uses semicolons, colons, dashes correctly in paragraph"),
            TeachingStep("teacher_model", "teacher", "paragraph_structure",
                        "Teacher: 'Topic sentence, supporting sentences, concluding sentence. Transition words.'"),
            TeachingStep("student_practice", "student", "paragraph_writing",
                        "Student writes 3 paragraphs with clear topic sentences and transitions"),
            TeachingStep("teacher_model", "teacher", "spelling_strategies",
                        "Teacher: 'Look-cover-write-check. Word families. Etymology for complex words.'"),
            TeachingStep("student_practice", "student", "spelling_application",
                        "Student writes 20-word dictation with complex words"),
            TeachingStep("check_mastery", "teacher", "assess_advanced_mechanics",
                        "Student writes 3 paragraphs: advanced punctuation, paragraphing, 97% spelling",
                        success_criteria="3 paragraphs: correct advanced punctuation, paragraphing, 97% spelling"),
        ],
        mastery_criteria="writes multi-paragraph text with advanced punctuation, paragraphing, 97% spelling",
        prerequisites=["G4:4.3"]
    ),

    TeachingProcedure(
        sub_strand_code="4.4",
        sub_strand_name="Guided compositions (advanced)",
        grade="G5",
        strand="writing",
        procedure_type=ProcedureType.SCAFFOLDED_PRODUCTION,
        learning_outcome="Learner writes structured compositions with thesis, evidence, and conclusion",
        steps=[
            TeachingStep("teacher_model", "teacher", "essay_structure",
                        "Teacher: 'Introduction (hook, thesis), 3 body paragraphs (topic, evidence, analysis), conclusion.'"),
            TeachingStep("student_practice", "student", "guided_essay",
                        "Student writes 5-paragraph essay using graphic organizer"),
            TeachingStep("teacher_model", "teacher", "argument_writing",
                        "Teacher: 'Write a persuasive paragraph with claim, evidence, reasoning.'"),
            TeachingStep("student_practice", "student", "argument_essay",
                        "Student writes a persuasive paragraph with claim, evidence, reasoning"),
            TeachingStep("teacher_feedback", "teacher", "essay_feedback",
                        "Teacher: 'Clear thesis? Evidence supports claim? Counterclaim addressed? Conventions?'"),
            TeachingStep("student_practice", "student", "independent_essay",
                        "Student writes independent essay: persuasive / informative / narrative"),
            TeachingStep("check_mastery", "teacher", "assess_composition",
                        "Student writes 5-paragraph essay: thesis, 3 evidence paragraphs, conclusion, conventions",
                        success_criteria="5-paragraph essay: thesis, evidence, analysis, conclusion, conventions"),
        ],
        mastery_criteria="writes 5-paragraph essay with thesis, evidence, analysis, conclusion, conventions",
        prerequisites=["G4:4.4"]
    ),

    # --- Missing Grammar: Modal Verbs - G5 ---
    TeachingProcedure(
        sub_strand_code="3.3",
        sub_strand_name="Modal Verbs (can, could, should, must, might, ought to)",
        grade="G5",
        strand="language_use",
        procedure_type=ProcedureType.CONCEPT_FORMATION,
        learning_outcome="Learner uses modal verbs for ability, obligation, advice, possibility",
        steps=[
            TeachingStep("teacher_model", "teacher", "can_could",
                        "Teacher: 'Can = ability now. Could = past ability or polite request. I can swim. Could you help?'"),
            TeachingStep("student_practice", "student", "can_could_drill",
                        "Student completes: I __ swim. __ you help me? When young, I __ run fast."),
            TeachingStep("teacher_model", "teacher", "must_should",
                        "Teacher: 'Must = strong obligation. Should = advice. You must wear uniform. You should eat vegetables.'"),
            TeachingStep("student_practice", "student", "must_should_drill",
                        "Student: You __ wear a helmet. You __ eat more fruit. I __ do homework."),
            TeachingStep("teacher_model", "teacher", "might",
                        "Teacher: 'Might = possibility. It might rain. She might come.'"),
            TeachingStep("student_practice", "student", "might_drill",
                        "Student: It __ rain tomorrow. He __ be late."),
            TeachingStep("check_mastery", "teacher", "assess_modals",
                        "Student uses can/could/must/should/might correctly in 15 sentences",
                        success_criteria="12/15 correct"),
        ],
        mastery_criteria="uses can/could/should/must/might appropriately for ability/obligation/advice/possibility",
        prerequisites=["G5:3.1"]
    ),

    # --- Missing Grammar: Gerunds & Infinitives - G5 ---
    TeachingProcedure(
        sub_strand_code="3.3",
        sub_strand_name="Gerunds and Infinitives",
        grade="G5",
        strand="language_use",
        procedure_type=ProcedureType.CONCEPT_FORMATION,
        learning_outcome="Learner distinguishes and uses gerunds (-ing) and infinitives (to + verb) after verbs",
        steps=[
            TeachingStep("teacher_model", "teacher", "gerund_intro",
                        "Teacher: 'Gerund = verb+ing as noun. I enjoy reading. Reading is fun.'"),
            TeachingStep("student_practice", "student", "gerund_drill",
                        "Student: I enjoy ___, I like ___, I hate ___ (reading, swimming, dancing)"),
            TeachingStep("teacher_model", "teacher", "infinitive_intro",
                        "Teacher: 'Infinitive = to + verb. I want to go. I need to study.'"),
            TeachingStep("student_practice", "student", "infinitive_drill",
                        "Student: I want to ___, I need to ___, I hope to ___"),
            TeachingStep("teacher_model", "teacher", "verb_patterns",
                        "Teacher: 'Some verbs take gerund (enjoy, avoid), some take infinitive (want, need), some both (like, start).'"),
            TeachingStep("student_practice", "student", "verb_pattern_sort",
                        "Student sorts: enjoy/avoid/finish → gerund; want/need/plan → infinitive; like/start → both"),
            TeachingStep("check_mastery", "teacher", "assess_gerund_infinitive",
                        "Student uses gerund/infinitive correctly after 20 common verbs",
                        success_criteria="16/20 correct"),
        ],
        mastery_criteria="uses gerunds and infinitives correctly after 20 common verbs (80% accuracy)",
        prerequisites=["G5:3.1"]
    ),

    # --- Missing Grammar: Participles as Adjectives - G5 ---
    TeachingProcedure(
        sub_strand_code="3.3",
        sub_strand_name="Participles as Adjectives (present/past participles)",
        grade="G5",
        strand="language_use",
        procedure_type=ProcedureType.CONCEPT_FORMATION,
        learning_outcome="Learner uses present and past participles as adjectives correctly",
        steps=[
            TeachingStep("teacher_model", "teacher", "present_participle",
                        "Teacher: 'The boring movie. The interesting book. -ing describes the cause of the feeling.'"),
            TeachingStep("student_practice", "student", "ing_adjectives",
                        "Student: The movie was bor___. The game was excit___. (boring, exciting)"),
            TeachingStep("teacher_model", "teacher", "past_participle",
                        "Teacher: 'The bored student. The broken window. -ed describes the receiver of the feeling/action.'"),
            TeachingStep("student_practice", "student", "ed_adjectives",
                        "Student: The child was bor___. The window was brok___. (bored, broken)"),
            TeachingStep("teacher_feedback", "teacher", "contrast_ing_ed",
                        "Teacher: 'I am bored (I feel it). The movie is boring (it causes it).'"),
            TeachingStep("student_practice", "student", "contrast_practice",
                        "Student: I am interest__ in the book. The book is interest__. (interested, interesting)"),
            TeachingStep("check_mastery", "teacher", "assess_participles",
                        "Student uses -ing/-ed adjectives correctly in 15 sentences",
                        success_criteria="12/15 correct"),
        ],
        mastery_criteria="distinguishes and uses present/past participles as adjectives correctly (80% accuracy)",
        prerequisites=["G5:3.2"]
    ),

    # --- Missing Grammar: Phrasal Verbs - G5 ---
    TeachingProcedure(
        sub_strand_code="3.4",
        sub_strand_name="Phrasal Verbs (common verb+particle combinations)",
        grade="G5",
        strand="language_use",
        procedure_type=ProcedureType.SKILL_DRILL,
        learning_outcome="Learner understands and uses common phrasal verbs in context",
        steps=[
            TeachingStep("teacher_model", "teacher", "phrasal_intro",
                        "Teacher: 'Phrasal verb = verb + particle. Meaning often changes: look up, give up, turn on.'"),
            TeachingStep("student_practice", "student", "phrasal_meaning",
                        "Student matches: look up (find), give up (quit), turn on (activate), turn off (deactivate)"),
            TeachingStep("teacher_model", "teacher", "separable_inseparable",
                        "Teacher: 'Separable: turn it on / turn on it. Inseparable: look after (not look them after).'"),
            TeachingStep("student_practice", "student", "phrasal_usage",
                        "Student writes sentences: turn on, put off, look after, get up, go on"),
            TeachingStep("check_mastery", "teacher", "assess_phrasal_verbs",
                        "Student uses 15 common phrasal verbs correctly in sentences",
                        success_criteria="12/15 correct"),
        ],
        mastery_criteria="uses 15 common phrasal verbs correctly in context",
        prerequisites=["G5:3.2"]
    ),

    # --- Supplementary Grammar: Perfect Aspects (present perfect, past perfect, future perfect) - G4 ---
    TeachingProcedure(
        sub_strand_code="3.5",
        sub_strand_name="Perfect Aspects (present perfect, past perfect, future perfect)",
        grade="G4",
        strand="language_use",
        procedure_type=ProcedureType.CONCEPT_FORMATION,
        learning_outcome="Learner uses perfect aspects to express completed actions with present relevance",
        steps=[
            TeachingStep("teacher_model", "teacher", "present_perfect",
                        "Teacher: 'I have finished my work. She has lived here for 5 years. (have/has + past participle)'"),
            TeachingStep("student_practice", "student", "present_perfect_drill",
                        "Student completes: I __ (finish) my homework. She __ (live) here since 2020."),
            TeachingStep("teacher_model", "teacher", "past_perfect",
                        "Teacher: 'I had finished when she arrived. (had + past participle for earlier past)'"),
            TeachingStep("student_practice", "student", "past_perfect_practice",
                        "Student: By the time we arrived, the movie __ (start). They __ (leave) before we came."),
            TeachingStep("teacher_model", "teacher", "future_perfect",
                        "Teacher: 'By tomorrow, I will have finished. (will have + past participle)'"),
            TeachingStep("student_practice", "student", "future_perfect_practice",
                        "Student: By next year, I __ (complete) my course. They __ (arrive) by noon."),
            TeachingStep("teacher_feedback", "teacher", "aspect_distinction",
                        "If 'I have saw': 'Have seen. Perfect = have/has/had + past participle.'"),
            TeachingStep("check_mastery", "teacher", "assess_perfect_aspects",
                        "Student uses present/past/future perfect correctly in 15 sentences",
                        success_criteria="12/15 correct"),
        ],
        mastery_criteria="uses present perfect, past perfect, future perfect correctly in context (80% accuracy)",
        prerequisites=["G4:3.1"]
    ),

    # --- Supplementary Grammar: Continuous/Progressive Aspects - G3 ---
    TeachingProcedure(
        sub_strand_code="3.4",
        sub_strand_name="Continuous/Progressive Aspects (present, past, future continuous)",
        grade="G3",
        strand="language_use",
        procedure_type=ProcedureType.CONCEPT_FORMATION,
        learning_outcome="Learner uses continuous aspects for actions in progress at specific times",
        steps=[
            TeachingStep("teacher_model", "teacher", "present_continuous",
                        "Teacher: 'I am reading now. She is playing. (am/is/are + verb-ing)'"),
            TeachingStep("student_practice", "student", "present_continuous_drill",
                        "Student: I __ (read). They __ (play). What __ you __ (do)?"),
            TeachingStep("teacher_model", "teacher", "past_continuous",
                        "Teacher: 'I was reading when she called. (was/were + verb-ing)'"),
            TeachingStep("student_practice", "student", "past_continuous_drill",
                        "Student: While I __ (read), the phone rang. They __ (play) when it started raining."),
            TeachingStep("teacher_model", "teacher", "future_continuous",
                        "Teacher: 'Tomorrow at 10, I will be studying. (will be + verb-ing)'"),
            TeachingStep("student_practice", "student", "future_continuous_drill",
                        "Student: At 8pm tonight, I __ (watch) a movie. We __ (travel) tomorrow."),
            TeachingStep("teacher_feedback", "teacher", "aspect_check",
                        "If 'I reading': 'Am reading. Continuous = be + verb-ing.'"),
            TeachingStep("check_mastery", "teacher", "assess_continuous",
                        "Student uses present/past/future continuous correctly in 15 sentences",
                        success_criteria="12/15 correct"),
        ],
        mastery_criteria="uses present, past, future continuous for actions in progress (80% accuracy)",
        prerequisites=["G3:3.2"]
    ),

    # --- Supplementary Grammar: Future Forms (will, going to, present continuous for future) - G3 ---
    TeachingProcedure(
        sub_strand_code="3.5",
        sub_strand_name="Future Forms (will, going to, present continuous for future)",
        grade="G3",
        strand="language_use",
        procedure_type=ProcedureType.CONCEPT_FORMATION,
        learning_outcome="Learner expresses future time using will, going to, and present continuous appropriately",
        steps=[
            TeachingStep("teacher_model", "teacher", "will_future",
                        "Teacher: 'Will = spontaneous decision, prediction. I will help you. It will rain.'"),
            TeachingStep("student_practice", "student", "will_practice",
                        "Student: I __ (help) you. It __ (be) sunny tomorrow."),
            TeachingStep("teacher_model", "teacher", "going_to_future",
                        "Teacher: 'Going to = plan, intention, prediction with evidence. I am going to study.'"),
            TeachingStep("student_practice", "student", "going_to_practice",
                        "Student: We __ (visit) grandparents. Look at clouds! It __ (rain)."),
            TeachingStep("teacher_model", "teacher", "present_continuous_future",
                        "Teacher: 'Present continuous for arranged future: I am meeting him tomorrow.'"),
            TeachingStep("student_practice", "student", "future_forms_practice",
                        "Student: Tomorrow I __ (meet) friends. I __ (buy) a car next year. Look! The bus __ (come)."),
            TeachingStep("teacher_feedback", "teacher", "future_form_choice",
                        "If 'I will meet him tomorrow' for arrangement: 'Use present continuous for arrangements.'"),
            TeachingStep("check_mastery", "teacher", "assess_future_forms",
                        "Student uses will/going to/present continuous correctly for future in 15 contexts",
                        success_criteria="12/15 correct"),
        ],
        mastery_criteria="chooses appropriate future form (will/going to/present continuous) for context (80% accuracy)",
        prerequisites=["G3:3.2"]
    ),

    # --- Supplementary Grammar: Perfect Aspects - G4 (supplement) ---
    TeachingProcedure(
        sub_strand_code="3.5",
        sub_strand_name="Perfect Aspects (present perfect, past perfect, future perfect)",
        grade="G4",
        strand="language_use",
        procedure_type=ProcedureType.CONCEPT_FORMATION,
        learning_outcome="Learner uses perfect aspects to express completed actions with present relevance",
        steps=[
            TeachingStep("teacher_model", "teacher", "present_perfect",
                        "Teacher: 'I have finished my work. She has lived here for 5 years. (have/has + past participle)'"),
            TeachingStep("student_practice", "student", "present_perfect_drill",
                        "Student completes: I __ (finish) my homework. She __ (live) here since 2020."),
            TeachingStep("teacher_model", "teacher", "past_perfect",
                        "Teacher: 'I had finished when she arrived. (had + past participle for earlier past)'"),
            TeachingStep("student_practice", "student", "past_perfect_practice",
                        "Student: By the time we arrived, the movie __ (start). They __ (leave) before we came."),
            TeachingStep("teacher_model", "teacher", "future_perfect",
                        "Teacher: 'By tomorrow, I will have finished. (will have + past participle)'"),
            TeachingStep("student_practice", "student", "future_perfect_practice",
                        "Student: By next year, I __ (complete) my course. They __ (arrive) by noon."),
            TeachingStep("teacher_feedback", "teacher", "aspect_distinction",
                        "If 'I have saw': 'Have seen. Perfect = have/has/had + past participle.'"),
            TeachingStep("check_mastery", "teacher", "assess_perfect_aspects",
                        "Student uses present/past/future perfect correctly in 15 sentences",
                        success_criteria="12/15 correct"),
        ],
        mastery_criteria="uses present perfect, past perfect, future perfect correctly in context (80% accuracy)",
        prerequisites=["G4:3.1"]
    ),

    # --- Supplementary Grammar: Semi-modal Verbs (have to, ought to, used to, need to, dare) - G4 ---
    TeachingProcedure(
        sub_strand_code="3.6",
        sub_strand_name="Semi-modal Verbs (have to, ought to, used to, need to, dare)",
        grade="G4",
        strand="language_use",
        procedure_type=ProcedureType.CONCEPT_FORMATION,
        learning_outcome="Learner uses semi-modal verbs for obligation, habit, necessity correctly",
        steps=[
            TeachingStep("teacher_model", "teacher", "have_to",
                        "Teacher: 'Have to = external obligation. I have to wear uniform. Do you have to go?'"),
            TeachingStep("student_practice", "student", "have_to_drill",
                        "Student: I __ wear a helmet. She __ (not) come early."),
            TeachingStep("teacher_model", "teacher", "ought_to",
                        "Teacher: 'Ought to = moral obligation, advice. You ought to apologize. We ought to help.'"),
            TeachingStep("student_practice", "student", "ought_to_drill",
                        "Student: You __ apologize. Drivers __ obey traffic rules."),
            TeachingStep("teacher_model", "teacher", "used_to",
                        "Teacher: 'Used to = past habit/state no longer true. I used to play football.'"),
            TeachingStep("student_practice", "student", "used_to_drill",
                        "Student: I __ (play) football. She __ (live) here. Did you __ (smoke)?"),
            TeachingStep("teacher_model", "teacher", "need_dare",
                        "Teacher: 'Need to = necessity. Need I come? Dare you jump?'"),
            TeachingStep("student_practice", "student", "need_dare_practice",
                        "Student: You __ (not) worry. __ you __ (dare) jump?"),
            TeachingStep("check_mastery", "teacher", "assess_semi_modals",
                        "Student uses have to/ought to/used to/need/dare correctly in 15 sentences",
                        success_criteria="12/15 correct"),
        ],
        mastery_criteria="uses semi-modal verbs for obligation, habit, necessity (80% accuracy)",
        prerequisites=["G4:3.1"]
    ),

    # --- Supplementary Grammar: Full Passive Voice - G4 ---
    TeachingProcedure(
        sub_strand_code="3.7",
        sub_strand_name="Passive Voice (all tenses, with/without agent)",
        grade="G4",
        strand="language_use",
        procedure_type=ProcedureType.CONCEPT_FORMATION,
        learning_outcome="Learner forms and uses passive voice in all tenses with and without agent",
        steps=[
            TeachingStep("teacher_model", "teacher", "passive_formation",
                        "Teacher: 'Active: They built the bridge. Passive: The bridge was built (by them).'"),
            TeachingStep("student_practice", "student", "passive_transformation",
                        "Student converts active → passive: present, past, future, perfect, continuous"),
            TeachingStep("teacher_model", "teacher", "passive_without_agent",
                        "Teacher: 'Use passive without agent when doer unknown/unimportant: The bridge was built in 1990.'"),
            TeachingStep("student_practice", "student", "passive_without_agent",
                        "Student: English __ (speak) here. The window __ (break) yesterday."),
            TeachingStep("teacher_feedback", "teacher", "agent_choice",
                        "If agent unnecessary: 'Don't say by someone. Just passive.'"),
            TeachingStep("check_mastery", "teacher", "assess_passive",
                        "Student forms passive in 5 tenses + chooses when to include agent",
                        success_criteria="12/15 correct transformations"),
        ],
        mastery_criteria="forms passive in all tenses, chooses agent appropriately (80% accuracy)",
        prerequisites=["G4:3.1"]
    ),

    # --- Supplementary Grammar: Full Reported Speech - G5 ---
    TeachingProcedure(
        sub_strand_code="3.5",
        sub_strand_name="Reported Speech (all types: statements, questions, commands, exclamations)",
        grade="G5",
        strand="language_use",
        procedure_type=ProcedureType.CONCEPT_FORMATION,
        learning_outcome="Learner converts direct speech to reported speech for all sentence types",
        steps=[
            TeachingStep("teacher_model", "teacher", "reported_statements",
                        'Teacher: \'She said, "I am happy." → She said she was happy. (tense backshift)\''),
            TeachingStep("student_practice", "student", "statement_reporting",
                        "Student converts 10 statements: tense backshift, pronoun change"),
            TeachingStep("teacher_model", "teacher", "reported_questions",
                        'Teacher: \'Yes/no: if/whether. Wh-: keep wh-word. "Where are you?" → He asked where I was.\''),
            TeachingStep("student_practice", "student", "question_reporting",
                        "Student converts: yes/no and wh-questions to reported speech"),
            TeachingStep("teacher_model", "teacher", "reported_commands",
                        'Teacher: \'Imperative → to-infinitive. "Sit down!" → He told me to sit down.\''),
            TeachingStep("student_practice", "student", "command_reporting",
                        "Student converts 5 commands to reported speech"),
            TeachingStep("teacher_model", "teacher", "reported_exclamations",
                        'Teacher: \'Exclamations → that-clause. "What a day!" → She exclaimed what a day it was.\''),
            TeachingStep("student_practice", "student", "exclamation_reporting",
                        "Student reports 3 exclamations"),
            TeachingStep("check_mastery", "teacher", "assess_reported_speech",
                        "Student converts 15 direct speech items (all types) to reported speech",
                        success_criteria="13/15 correct"),
        ],
        mastery_criteria="reports statements, questions, commands, exclamations with correct backshift and structure",
        prerequisites=["G5:3.2"]
    ),

    # --- Supplementary Grammar: Full Relative Clauses - G5 ---
    TeachingProcedure(
        sub_strand_code="3.6",
        sub_strand_name="Relative Clauses (defining, non-defining, reduced, prepositional)",
        grade="G5",
        strand="language_use",
        procedure_type=ProcedureType.CONCEPT_FORMATION,
        learning_outcome="Learner uses all types of relative clauses correctly",
        steps=[
            TeachingStep("teacher_model", "teacher", "defining_relative",
                        "Teacher: 'Defining: The boy who won. (essential, no commas).'"),
            TeachingStep("student_practice", "student", "defining_practice",
                        "Student combines: The book is mine. + I lost it. → The book which I lost is mine."),
            TeachingStep("teacher_model", "teacher", "non_defining",
                        "Teacher: 'Non-defining: My brother, who is tall, won. (extra info, commas).'"),
            TeachingStep("student_practice", "student", "non_defining_practice",
                        "Student adds non-defining clauses: My mother, who is a doctor, helped me."),
            TeachingStep("teacher_model", "teacher", "prepositional_relative",
                        "Teacher: 'The house in which I live. The person to whom I spoke.'"),
            TeachingStep("student_practice", "student", "prepositional_relative",
                        "Student: The chair on which I sat. The person to whom I spoke."),
            TeachingStep("teacher_model", "teacher", "reduced_relative",
                        "Teacher: 'The man standing there is my father. (who is standing → standing)'"),
            TeachingStep("student_practice", "student", "reduced_relative",
                        "Student reduces: The book which is on the table → The book on the table."),
            TeachingStep("check_mastery", "teacher", "assess_relative_clauses",
                        "Student uses defining, non-defining, prepositional, reduced relative clauses correctly",
                        success_criteria="12/15 correct"),
        ],
        mastery_criteria="uses all relative clause types correctly (defining, non-defining, prepositional, reduced)",
        prerequisites=["G5:3.1"]
    ),

    # --- Supplementary Grammar: Full Passive Voice - G5 ---
    TeachingProcedure(
        sub_strand_code="3.7",
        sub_strand_name="Passive Voice (all tenses, with/without agent, causative passive)",
        grade="G5",
        strand="language_use",
        procedure_type=ProcedureType.CONCEPT_FORMATION,
        learning_outcome="Learner masters passive voice in all tenses including causative passive",
        steps=[
            TeachingStep("teacher_model", "teacher", "passive_all_tenses",
                        "Teacher: 'Present: is built. Past: was built. Future: will be built. Perfect: has been built. Continuous: is being built.'"),
            TeachingStep("student_practice", "student", "passive_all_tenses",
                        "Student transforms active → passive in 6 tenses"),
            TeachingStep("teacher_model", "teacher", "causative_passive",
                        "Teacher: 'Have/get + object + past participle. I had my car repaired. (causative, not passive)'"),
            TeachingStep("student_practice", "student", "causative_vs_passive",
                        "Student distinguishes: The car was repaired (passive) vs I had the car repaired (causative)"),
            TeachingStep("teacher_model", "teacher", "passive_infinitives_gerunds",
                        "Teacher: 'To be done, being done, having been done. He wants to be heard.'"),
            TeachingStep("check_mastery", "teacher", "assess_full_passive",
                        "Student uses passive in 6 tenses + causative + passive infinitives/gerunds",
                        success_criteria="15/20 correct"),
        ],
        mastery_criteria="masters passive in all tenses, causative, and passive infinitives/gerunds",
        prerequisites=["G5:3.1"]
    ),
]


# ============================================================
# G6 Procedures
# ============================================================

G6_PROCEDURES = [
    # ===== LISTENING & SPEAKING =====
    TeachingProcedure(
        sub_strand_code="1.1",
        sub_strand_name="Pronunciation and vocabulary (mastery)",
        grade="G6",
        strand="listening_speaking",
        procedure_type=ProcedureType.SKILL_DRILL,
        learning_outcome="Learner masters pronunciation of all word types and uses vocabulary precisely",
        steps=[
            TeachingStep("teacher_model", "teacher", "mastery_words",
                        "Teacher: 'Butterfly. Scramble. Unbelievable. Photograph.'"),
            TeachingStep("student_practice", "student", "mastery_drill",
                        "Student: syllables, stress, meaning, usage"),
            TeachingStep("check_mastery", "teacher", "assess_mastery",
                        "Student: 20 mastery words + 30 precise vocabulary",
                        success_criteria="50/50 correct"),
        ],
        mastery_criteria="masters pronunciation of 20 complex words + precise use of 30 vocabulary words",
        prerequisites=["G5:1.1"]
    ),

    # ===== READING =====
    TeachingProcedure(
        sub_strand_code="2.1",
        sub_strand_name="Extensive reading (mastery)",
        grade="G6",
        strand="reading",
        procedure_type=ProcedureType.SKILL_DRILL,
        learning_outcome="Learner reads widely across genres, analyzes themes, and responds critically",
        steps=[
            TeachingStep("teacher_model", "teacher", "genre_exploration",
                        "Teacher: 'Explore fiction, non-fiction, poetry, drama. Compare themes across texts.'"),
            TeachingStep("student_practice", "student", "wide_reading",
                        "Student reads 10+ books/term across genres, maintains analytical journal"),
            TeachingStep("teacher_model", "teacher", "literary_analysis",
                        "Teacher: 'Identify theme, author purpose, point of view, literary devices.'"),
            TeachingStep("student_practice", "student", "literary_response",
                        "Student writes analytical responses: theme, author craft, personal response"),
            TeachingStep("check_mastery", "teacher", "assess_extensive_reading_mastery",
                        "Student reads 10+ books/term, writes analytical responses for 5+ books",
                        success_criteria="10+ books/term, 5+ analytical responses"),
        ],
        mastery_criteria="reads 10+ books/term across genres with analytical responses",
        prerequisites=["G5:2.1"]
    ),

    TeachingProcedure(
        sub_strand_code="2.2",
        sub_strand_name="Intensive reading (mastery)",
        grade="G6",
        strand="reading",
        procedure_type=ProcedureType.GUIDED_DISCOVERY,
        learning_outcome="Learner analyzes complex texts for author craft, bias, and rhetorical strategies",
        steps=[
            TeachingStep("teacher_model", "teacher", "critical_reading",
                        "Teacher: 'Analyze author purpose, tone, bias, persuasive techniques.'"),
            TeachingStep("student_practice", "student", "critical_analysis",
                        "Student identifies: author purpose, tone, bias, persuasive techniques, logical fallacies"),
            TeachingStep("teacher_model", "teacher", "text_comparison",
                        "Teacher: 'Compare two texts on same topic: different perspectives, techniques.'"),
            TeachingStep("student_practice", "student", "comparative_analysis",
                        "Student compares 2 texts on same topic: perspective, evidence, language"),
            TeachingStep("teacher_feedback", "teacher", "deepen_analysis",
                        "Probe: 'How does word choice reveal bias? What evidence supports the claim?'"),
            TeachingStep("check_mastery", "teacher", "assess_critical_reading",
                        "Student analyzes text: purpose + tone + bias + 2 techniques + comparison",
                        success_criteria="accurate analysis of purpose, tone, bias, techniques"),
        ],
        mastery_criteria="analyzes texts for purpose, tone, bias, techniques, and compares texts",
        prerequisites=["G5:2.2"]
    ),

    TeachingProcedure(
        sub_strand_code="2.3",
        sub_strand_name="Fluency (mastery)",
        grade="G6",
        strand="reading",
        procedure_type=ProcedureType.SKILL_DRILL,
        learning_outcome="Learner reads grade-level text at 120 wpm with 98% accuracy and nuanced expression",
        steps=[
            TeachingStep("teacher_model", "teacher", "expert_fluency",
                        "Teacher reads with nuanced prosody: pacing, emphasis, character voices"),
            TeachingStep("student_practice", "student", "performance_reading",
                        "Student prepares and performs reading with full expression"),
            TeachingStep("teacher_feedback", "teacher", "refine_prosody",
                        "If mechanical: 'Where does the emotion change? Show it in your voice.'",
                        correction_rule="emotional_prosody_cues"),
            TeachingStep("student_practice", "student", "fluency_assessment",
                        "Student reads new passage 1 min: target 120 wpm"),
            TeachingStep("check_mastery", "teacher", "assess_mastery_fluency",
                        "Cold read: 120 wpm @ 98% acc + nuanced expression",
                        success_criteria="120 wpm @ 98% acc + nuanced expression, 2 passages"),
        ],
        mastery_criteria="reads unfamiliar text at 120 wpm, 98% accuracy, with nuanced expression",
        prerequisites=["G5:2.3"]
    ),

    # ===== LANGUAGE USE =====
    TeachingProcedure(
        sub_strand_code="3.1",
        sub_strand_name="Word classes (mastery)",
        grade="G6",
        strand="language_use",
        procedure_type=ProcedureType.CONCEPT_FORMATION,
        learning_outcome="Learner masters all word classes with nuanced subcategories and usage",
        steps=[
            TeachingStep("teacher_model", "teacher", "mastery_nouns",
                        "Teacher: 'Concrete/abstract, countable/uncountable, collective, compound, gerund, verbal nouns.'"),
            TeachingStep("student_practice", "student", "noun_mastery",
                        "Student classifies 30 nouns into all subcategories with justification"),
            TeachingStep("teacher_model", "teacher", "mastery_verbs",
                        "Teacher: 'Transitive/intransitive, ditransitive, linking, auxiliary, modal, phrasal, causative.'"),
            TeachingStep("student_practice", "student", "verb_mastery",
                        "Student identifies verb types, valency, and patterns in 20 sentences"),
            TeachingStep("teacher_model", "teacher", "mastery_modifiers",
                        "Teacher: 'Adjectives: attributive/predicative, gradable/non-gradable. Adverbs: all types, sentence adverbs.'"),
            TeachingStep("student_practice", "student", "modifier_mastery",
                        "Student classifies 30 adjectives/adverbs by type, position, gradability"),
            TeachingStep("teacher_model", "teacher", "function_words_mastery",
                        "Teacher: 'Determiners (articles, quantifiers, demonstratives), prepositions (complex), conjunctions (sub/co).'"),
            TeachingStep("student_practice", "student", "function_word_mastery",
                        "Student analyzes function words in complex text"),
            TeachingStep("check_mastery", "teacher", "assess_word_class_mastery",
                        "Student classifies 50 words into all classes/subcategories with 95% accuracy",
                        success_criteria="48/50 correct with subcategories"),
        ],
        mastery_criteria="masters all word classes with detailed subcategories (95% accuracy)",
        prerequisites=["G5:3.1"]
    ),

    TeachingProcedure(
        sub_strand_code="3.2",
        sub_strand_name="Language patterns (mastery)",
        grade="G6",
        strand="language_use",
        procedure_type=ProcedureType.CONCEPT_FORMATION,
        learning_outcome="Learner masters complex sentence patterns including all conditionals, reported speech, and transformations",
        steps=[
            TeachingStep("teacher_model", "teacher", "all_conditionals",
                        "Teacher: 'Zero: If water boils, it turns to steam. 1st: If it rains, I will stay. 2nd: If I won, I would travel. 3rd: If I had known, I would have come. Mixed: If I had studied, I would be a doctor now.'"),
            TeachingStep("student_practice", "student", "conditional_mastery",
                        "Student writes 5 of each conditional type + 3 mixed"),
            TeachingStep("teacher_model", "teacher", "advanced_reported_speech",
                        "Teacher: 'Free indirect speech: He thought, why did she leave? Questions in reported speech.'"),
            TeachingStep("student_practice", "student", "reported_speech_mastery",
                        "Student transforms 15 direct → indirect including questions, commands, exclamations"),
            TeachingStep("teacher_model", "teacher", "advanced_transformations",
                        "Teacher: 'Cleft sentences: It was John who called. Fronting: Rarely have I seen such beauty. Inversion: Never have I seen.'"),
            TeachingStep("student_practice", "student", "transformation_mastery",
                        "Student performs 15 transformations: active/passive, direct/indirect, cleft, fronting, inversion"),
            TeachingStep("check_mastery", "teacher", "assess_pattern_mastery",
                        "Student performs 30 transformations (conditionals, reported speech, structural) at 90% accuracy",
                        success_criteria="27/30 transformations correct"),
        ],
        mastery_criteria="masters all conditional forms, reported speech, and advanced transformations",
        prerequisites=["G5:3.2"]
    ),

    # --- Missing Grammar: Gerunds & Infinitives - G5 (already added above, but need for G6 advanced) ---
    TeachingProcedure(
        sub_strand_code="3.2",
        sub_strand_name="Advanced Gerund/Infinitive Patterns (passive, perfect, possessive)",
        grade="G6",
        strand="language_use",
        procedure_type=ProcedureType.CONCEPT_FORMATION,
        learning_outcome="Learner uses advanced gerund/infinitive forms including passive, perfect, and possessive + gerund",
        steps=[
            TeachingStep("teacher_model", "teacher", "passive_infinitive",
                        "Teacher: 'I want to be heard. He expects to be invited. (to be + past participle)'"),
            TeachingStep("student_practice", "student", "passive_infinitive_practice",
                        "Student: I want to be chosen. She hopes to be selected. They expect to be paid."),
            TeachingStep("teacher_model", "teacher", "perfect_gerund_infinitive",
                        "Teacher: 'I regret having said that. He claims to have finished. (having + past participle / to have + past participle)'"),
            TeachingStep("student_practice", "student", "perfect_forms",
                        "Student: I regret having said it. He claims to have finished. She denies having taken it."),
            TeachingStep("teacher_model", "teacher", "possessive_gerund",
                        "Teacher: 'I appreciate your helping me. He insisted on my staying. (possessive + gerund)'"),
            TeachingStep("student_practice", "student", "possessive_gerund_practice",
                        "Student: I appreciate your coming. She insisted on my staying. We objected to their leaving."),
            TeachingStep("check_mastery", "teacher", "assess_advanced_gerund_inf",
                        "Student uses passive infinitive, perfect gerund/infinitive, possessive+gerund correctly",
                        success_criteria="12/15 correct"),
        ],
        mastery_criteria="uses advanced gerund/infinitive patterns (passive, perfect, possessive) correctly",
        prerequisites=["G5:3.3"]
    ),

    # --- Missing Grammar: Advanced Participles - G6 ---
    TeachingProcedure(
        sub_strand_code="3.3",
        sub_strand_name="Advanced Participles (dangling, absolute, reduced clauses)",
        grade="G6",
        strand="language_use",
        procedure_type=ProcedureType.CONCEPT_FORMATION,
        learning_outcome="Learner uses participle clauses correctly and avoids dangling participles",
        steps=[
            TeachingStep("teacher_model", "teacher", "participle_clauses",
                        "Teacher: 'Walking to school, I saw a bird. (reduced: While I was walking...)'"),
            TeachingStep("student_practice", "student", "participle_reduction",
                        "Student reduces: While I was reading, I fell asleep → Reading, I fell asleep."),
            TeachingStep("teacher_model", "teacher", "dangling_participles",
                        "Teacher: 'Walking to school, the rain started. (Wrong! Rain didn't walk.) Correct: Walking to school, I got wet.'"),
            TeachingStep("student_practice", "student", "fix_dangling",
                        "Student fixes: Having finished the work, the TV was turned on. → Having finished the work, I turned on the TV."),
            TeachingStep("teacher_model", "teacher", "absolute_construction",
                        "Teacher: 'The meeting over, we left. The weather being fine, we went out. (noun + participle)'"),
            TeachingStep("check_mastery", "teacher", "assess_advanced_participles",
                        "Student writes 5 sentences with participle clauses, no dangling modifiers",
                        success_criteria="5/5 sentences correct, no dangling modifiers"),
        ],
        mastery_criteria="uses participle clauses correctly; avoids dangling modifiers; uses absolute constructions",
        prerequisites=["G5:3.3"]
    ),

    # ===== WRITING =====
    TeachingProcedure(
        sub_strand_code="4.1",
        sub_strand_name="Creative writing (mastery)",
        grade="G6",
        strand="writing",
        procedure_type=ProcedureType.SCAFFOLDED_PRODUCTION,
        learning_outcome="Learner crafts polished narratives with sophisticated techniques",
        steps=[
            TeachingStep("teacher_model", "teacher", "advanced_narrative_techniques",
                        "Teacher: 'Multiple perspectives, non-linear structure, unreliable narrator, symbolism.'"),
            TeachingStep("student_practice", "student", "experimental_narrative",
                        "Student writes story using: flashback, multiple POV, or symbolism"),
            TeachingStep("teacher_model", "teacher", "voice_and_style",
                        "Teacher: 'Develop distinctive voice. Vary syntax for rhythm. Use motif and foreshadowing.'"),
            TeachingStep("student_practice", "student", "style_development",
                        "Student writes 2 pieces with distinct voices/styles"),
            TeachingStep("student_practice", "student", "polished_narrative",
                        "Student writes 5+ page story with sophisticated techniques"),
            TeachingStep("teacher_feedback", "teacher", "mastery_feedback",
                        "Teacher evaluates: voice, structure, language, conventions, originality"),
            TeachingStep("student_practice", "student", "final_polish",
                        "Student revises for publication-quality narrative"),
            TeachingStep("check_mastery", "teacher", "assess_mastery_creative",
                        "Student produces publication-quality narrative with sophisticated techniques",
                        success_criteria="publication-quality narrative with advanced techniques"),
        ],
        mastery_criteria="produces publication-quality narrative with sophisticated narrative techniques",
        prerequisites=["G5:4.1"]
    ),

    TeachingProcedure(
        sub_strand_code="4.2",
        sub_strand_name="Functional writing (mastery)",
        grade="G6",
        strand="writing",
        procedure_type=ProcedureType.SCAFFOLDED_PRODUCTION,
        learning_outcome="Learner produces professional-quality functional texts for diverse purposes",
        steps=[
            TeachingStep("teacher_model", "teacher", "professional_correspondence",
                        "Teacher: 'Business email, formal complaint, job application, persuasive letter.'"),
            TeachingStep("student_practice", "student", "professional_letters",
                        "Student writes: job application, complaint letter, persuasive letter to editor"),
            TeachingStep("teacher_model", "teacher", "formal_report",
                        "Teacher: 'Executive summary, methodology, findings, analysis, recommendations, appendices.'"),
            TeachingStep("student_practice", "student", "formal_report_writing",
                        "Student writes: research report / project proposal / feasibility study"),
            TeachingStep("teacher_model", "teacher", "argumentative_essay",
                        "Teacher: 'Thesis, evidence, counterargument, rebuttal, rhetorical appeals.'"),
            TeachingStep("student_practice", "student", "argumentative_writing",
                        "Student writes: position paper on current issue with research"),
            TeachingStep("check_mastery", "teacher", "assess_mastery_functional",
                        "Student produces: formal letter, formal report, argumentative essay - all professional quality",
                        success_criteria="3 professional texts: correct format, persuasive, error-free"),
        ],
        mastery_criteria="produces professional-quality formal letter, report, and argumentative essay",
        prerequisites=["G5:4.2"]
    ),

    TeachingProcedure(
        sub_strand_code="4.3",
        sub_strand_name="Mechanics of writing (mastery)",
        grade="G6",
        strand="writing",
        procedure_type=ProcedureType.SKILL_DRILL,
        learning_outcome="Learner demonstrates mastery of all writing conventions for publication",
        steps=[
            TeachingStep("teacher_model", "teacher", "publication_mechanics",
                        "Teacher: 'Style guides (APA/MLA), citations, bibliography, footnotes, ellipsis, brackets.'"),
            TeachingStep("student_practice", "student", "citation_practice",
                        "Student writes referenced paragraph with in-text citations and bibliography"),
            TeachingStep("teacher_model", "teacher", "advanced_editing",
                        "Teacher: 'Line editing: clarity, concision, flow. Copy editing: grammar, consistency. Proofreading: final polish.'"),
            TeachingStep("student_practice", "student", "self_editing",
                        "Student self-edits 2-page piece using editing checklist"),
            TeachingStep("check_mastery", "teacher", "assess_mastery_mechanics",
                        "Student produces 2-page publication-ready text with full referencing",
                        success_criteria="2-page publication-ready text: correct citations, mechanics, style"),
        ],
        mastery_criteria="produces publication-ready text with full referencing and professional mechanics",
        prerequisites=["G5:4.3"]
    ),

    TeachingProcedure(
        sub_strand_code="4.4",
        sub_strand_name="Guided compositions (mastery)",
        grade="G6",
        strand="writing",
        procedure_type=ProcedureType.SCAFFOLDED_PRODUCTION,
        learning_outcome="Learner produces extended, research-based compositions independently",
        steps=[
            TeachingStep("teacher_model", "teacher", "research_process",
                        "Teacher: 'Question → sources → notes → outline → draft → cite → revise → edit.'"),
            TeachingStep("student_practice", "student", "research_paper",
                        "Student writes 5-page research paper: question, sources, outline, draft, citations"),
            TeachingStep("teacher_model", "teacher", "literary_analysis_essay",
                        "Teacher: 'Thesis on theme/character. Evidence from text. Analysis not summary.'"),
            TeachingStep("student_practice", "student", "literary_essay",
                        "Student writes 4-page literary analysis essay with textual evidence"),
            TeachingStep("teacher_feedback", "teacher", "final_feedback",
                        "Teacher: 'Thesis arguable? Evidence integrated? Analysis deep? Citations correct? Style polished?'"),
            TeachingStep("check_mastery", "teacher", "assess_mastery_composition",
                        "Student produces: research paper + literary essay, both publication-ready",
                        success_criteria="research paper + literary essay: both publication-ready"),
        ],
        mastery_criteria="produces research paper and literary analysis essay, both publication-ready",
        prerequisites=["G5:4.4"]
    ),
]


# ============================================================
# G7 Procedures (Junior Secondary)
# ============================================================

G7_PROCEDURES = [
    TeachingProcedure(
        sub_strand_code="1.1",
        sub_strand_name="Listening comprehension",
        grade="G7",
        strand="listening_speaking",
        procedure_type=ProcedureType.GUIDED_DISCOVERY,
        learning_outcome="Learner comprehends main ideas and details from spoken texts",
        steps=[
            TeachingStep("teacher_model", "teacher", "active_listening",
                        "Teacher: 'Listen for: who, what, where, when, why, how.'"),
            TeachingStep("student_practice", "student", "note_taking",
                        "Student listens to 2-min passage, takes notes on 5W+H"),
            TeachingStep("teacher_feedback", "teacher", "check_comprehension",
                        "Questions: main idea, 3 details, inference, speaker purpose"),
            TeachingStep("student_practice", "student", "summarize",
                        "Student gives 1-minute oral summary from notes"),
            TeachingStep("check_mastery", "teacher", "assess_listening",
                        "Student: identifies main idea + 4/5 details + 1 inference from new passage",
                        success_criteria="main idea + 4/5 details + 1 inference"),
        ],
        mastery_criteria="identifies main idea, 4/5 details, and 1 inference from 3-min passage",
        prerequisites=["G6:1.1"]
    ),

    # --- Missing Grammar: Subjunctive Mood (mandative, formulaic) - G7 ---
    TeachingProcedure(
        sub_strand_code="3.2",
        sub_strand_name="Subjunctive Mood (mandative, formulaic)",
        grade="G7",
        strand="language_use",
        procedure_type=ProcedureType.CONCEPT_FORMATION,
        learning_outcome="Learner recognizes and uses subjunctive mood for mandates, recommendations, and formulaic expressions",
        steps=[
            TeachingStep("teacher_model", "teacher", "mandative_subjunctive",
                        "Teacher: 'I recommend that he study. She insists that he be on time. (base form after that)'"),
            TeachingStep("student_practice", "student", "mandative_practice",
                        "Student: The teacher requires that he __ (attend). They demand that she __ (leave)."),
            TeachingStep("teacher_model", "teacher", "formulaic_subjunctive",
                        "Teacher: 'Fixed expressions: God save the King. Be that as it may. Come what may.'"),
            TeachingStep("student_practice", "student", "formulaic_practice",
                        "Student completes: God ___ the Queen. Be that as it ___, ___ what may."),
            TeachingStep("teacher_feedback", "teacher", "distinguish_indicative",
                        "If 'he studies': 'After recommend, use base form: he study.'"),
            TeachingStep("check_mastery", "teacher", "assess_subjunctive",
                        "Student uses mandative and formulaic subjunctive correctly in 10 sentences",
                        success_criteria="8/10 correct"),
        ],
        mastery_criteria="uses mandative and formulaic subjunctive correctly (80% accuracy)",
        prerequisites=["G7:3.1"]
    ),

    # --- Missing Grammar: Passive Causative (have/get something done) - G7 ---
    TeachingProcedure(
        sub_strand_code="3.3",
        sub_strand_name="Passive Causative (have/get something done)",
        grade="G7",
        strand="language_use",
        procedure_type=ProcedureType.CONCEPT_FORMATION,
        learning_outcome="Learner uses have/get + object + past participle for causative passive",
        steps=[
            TeachingStep("teacher_model", "teacher", "causative_structure",
                        "Teacher: 'Have/get + object + past participle. I had my car repaired. She got her hair cut.'"),
            TeachingStep("student_practice", "student", "causative_drill",
                        "Student: I had my car __ (repair). She got her hair __ (cut)."),
            TeachingStep("teacher_model", "teacher", "have_vs_get",
                        "Teacher: 'Have = arrange for someone to do. Get = more informal, often implies effort.'"),
            TeachingStep("student_practice", "student", "have_get_choice",
                        "Student: I __ my car washed. She __ her roof fixed."),
            TeachingStep("teacher_feedback", "teacher", "correct_form",
                        "If 'I had repaired my car': 'You didn't repair it yourself. I had it repaired.'"),
            TeachingStep("check_mastery", "teacher", "assess_causative",
                        "Student uses have/get + object + past participle correctly in 10 sentences",
                        success_criteria="8/10 correct"),
        ],
        mastery_criteria="uses have/get + object + past participle correctly for causative passive (80% accuracy)",
        prerequisites=["G7:3.1"]
    ),

    # --- Missing Grammar: Gerunds & Infinitives - G7 (advanced) ---
    TeachingProcedure(
        sub_strand_code="3.4",
        sub_strand_name="Gerunds and Infinitives (advanced patterns: passive, perfect, possessive)",
        grade="G7",
        strand="language_use",
        procedure_type=ProcedureType.CONCEPT_FORMATION,
        learning_outcome="Learner uses advanced gerund/infinitive forms including passive, perfect, and possessive + gerund",
        steps=[
            TeachingStep("teacher_model", "teacher", "passive_infinitive",
                        "Teacher: 'I want to be heard. He expects to be invited. (to be + past participle)'"),
            TeachingStep("student_practice", "student", "passive_infinitive_practice",
                        "Student: I want to be chosen. She hopes to be selected. They expect to be paid."),
            TeachingStep("teacher_model", "teacher", "perfect_gerund_infinitive",
                        "Teacher: 'I regret having said that. He claims to have finished. (having + past participle / to have + past participle)'"),
            TeachingStep("student_practice", "student", "perfect_forms",
                        "Student: I regret having said it. He claims to have finished. She denies having taken it."),
            TeachingStep("teacher_model", "teacher", "possessive_gerund",
                        "Teacher: 'I appreciate your helping me. He insisted on my staying. (possessive + gerund)'"),
            TeachingStep("student_practice", "student", "possessive_gerund_practice",
                        "Student: I appreciate your coming. She insisted on my staying. We objected to their leaving."),
            TeachingStep("check_mastery", "teacher", "assess_advanced_gerund_inf",
                        "Student uses passive infinitive, perfect gerund/infinitive, possessive+gerund correctly",
                        success_criteria="12/15 correct"),
        ],
        mastery_criteria="uses advanced gerund/infinitive patterns (passive, perfect, possessive) correctly",
        prerequisites=["G6:3.3"]
    ),

    # --- Missing Grammar: Participles (advanced) - G7 ---
    TeachingProcedure(
        sub_strand_code="3.4",
        sub_strand_name="Advanced Participles (dangling, absolute, reduced clauses)",
        grade="G7",
        strand="language_use",
        procedure_type=ProcedureType.CONCEPT_FORMATION,
        learning_outcome="Learner uses participle clauses correctly and avoids dangling participles",
        steps=[
            TeachingStep("teacher_model", "teacher", "participle_clauses",
                        "Teacher: 'Walking to school, I saw a bird. (reduced: While I was walking...)'"),
            TeachingStep("student_practice", "student", "participle_reduction",
                        "Student reduces: While I was reading, I fell asleep → Reading, I fell asleep."),
            TeachingStep("teacher_model", "teacher", "dangling_participles",
                        "Teacher: 'Walking to school, the rain started. (Wrong! Rain didn't walk.) Correct: Walking to school, I got wet.'"),
            TeachingStep("student_practice", "student", "fix_dangling",
                        "Student fixes: Having finished the work, the TV was turned on. → Having finished the work, I turned on the TV."),
            TeachingStep("teacher_model", "teacher", "absolute_construction",
                        "Teacher: 'The meeting over, we left. The weather being fine, we went out. (noun + participle)'"),
            TeachingStep("check_mastery", "teacher", "assess_advanced_participles",
                        "Student writes 5 sentences with participle clauses, no dangling modifiers",
                        success_criteria="5/5 sentences correct, no dangling modifiers"),
        ],
        mastery_criteria="uses participle clauses correctly; avoids dangling modifiers; uses absolute constructions",
        prerequisites=["G6:3.3"]
    ),

    # --- Missing Grammar: Unreal Past / Third Conditional / Wish - G8 (brought forward) ---
    TeachingProcedure(
        sub_strand_code="3.3",
        sub_strand_name="Unreal Past / Third Conditional / Wish & If Only",
        grade="G8",
        strand="language_use",
        procedure_type=ProcedureType.CONCEPT_FORMATION,
        learning_outcome="Learner uses unreal past for hypothetical situations, third conditional, and wish/if only",
        steps=[
            TeachingStep("teacher_model", "teacher", "third_conditional",
                        "Teacher: 'If I had known, I would have come. (past perfect → would have + past participle)'"),
            TeachingStep("student_practice", "student", "third_conditional_practice",
                        "Student: If I had studied, I __ (pass). If she had come, we __ (have fun)."),
            TeachingStep("teacher_model", "teacher", "wish_if_only",
                        "Teacher: 'I wish I knew the answer. (past tense for present wish). If only I had more time.'"),
            TeachingStep("student_practice", "student", "wish_practice",
                        "Student: I wish I __ (know) the answer. If only I __ (have) more money."),
            TeachingStep("teacher_feedback", "teacher", "correct_form",
                        "If 'I wish I know': 'Wish = unreal. Use past: I wish I knew.'"),
            TeachingStep("check_mastery", "teacher", "assess_unreal_past",
                        "Student uses third conditional and wish/if only correctly in 12 sentences",
                        success_criteria="10/12 correct"),
        ],
        mastery_criteria="uses third conditional and wish/if only for unreal situations correctly (80% accuracy)",
        prerequisites=["G8:3.1"]
    ),

    # --- Missing Grammar: Passive Causative (have/get something done) - G8 ---
    TeachingProcedure(
        sub_strand_code="3.3",
        sub_strand_name="Passive Causative (have/get something done) - Advanced",
        grade="G8",
        strand="language_use",
        procedure_type=ProcedureType.CONCEPT_FORMATION,
        learning_outcome="Learner uses have/get + object + past participle with modals and in complex sentences",
        steps=[
            TeachingStep("teacher_model", "teacher", "causative_with_modals",
                        "Teacher: 'I must have my car repaired. She should get her roof fixed. (modal + have/get + object + past participle)'"),
            TeachingStep("student_practice", "student", "causative_modal_practice",
                        "Student: You must have your car __ (service). We should get the roof __ (repair)."),
            TeachingStep("teacher_model", "teacher", "causative_passive",
                        "Teacher: 'The car was repaired. (passive) vs I had the car repaired. (causative)'"),
            TeachingStep("student_practice", "student", "causative_vs_passive",
                        "Student: The roof was repaired. / I had the roof repaired. (different focus)"),
            TeachingStep("check_mastery", "teacher", "assess_advanced_causative",
                        "Student uses have/get causative with modals and distinguishes from passive",
                        success_criteria="8/10 correct"),
        ],
        mastery_criteria="uses have/get causative with modals and distinguishes from passive voice",
        prerequisites=["G7:3.3"]
    ),
]


# ============================================================
# G8 Procedures
# ============================================================

G8_PROCEDURES = [
    TeachingProcedure(
        sub_strand_code="1.1",
        sub_strand_name="Listening comprehension (advanced)",
        grade="G8",
        strand="listening_speaking",
        procedure_type=ProcedureType.GUIDED_DISCOVERY,
        learning_outcome="Learner analyzes speaker's purpose, tone, and bias in complex spoken texts",
        steps=[
            TeachingStep("teacher_model", "teacher", "critical_listening",
                        "Teacher: 'Listen for: fact vs opinion, tone, speaker purpose.'"),
            TeachingStep("student_practice", "student", "analyze_audio",
                        "Student listens to speech: identifies purpose, tone, bias, evidence"),
            TeachingStep("teacher_feedback", "teacher", "deepen_analysis",
                        "Probe: 'How do you know it's opinion? What words show tone?'"),
            TeachingStep("check_mastery", "teacher", "assess_critical_listening",
                        "Student: purpose + tone + 1 bias example + 2 evidence quotes",
                        success_criteria="purpose + tone + bias + 2 quotes from 5-min audio"),
        ],
        mastery_criteria="analyzes purpose, tone, bias with textual evidence from 5-min passage",
        prerequisites=["G7:1.1"]
    ),

    # --- Missing Grammar: Unreal Past / Third Conditional / Wish - G8 ---
    TeachingProcedure(
        sub_strand_code="3.2",
        sub_strand_name="Unreal Past / Third Conditional / Wish & If Only",
        grade="G8",
        strand="language_use",
        procedure_type=ProcedureType.CONCEPT_FORMATION,
        learning_outcome="Learner uses unreal past for hypothetical situations, third conditional, and wish/if only",
        steps=[
            TeachingStep("teacher_model", "teacher", "third_conditional",
                        "Teacher: 'If I had known, I would have come. (past perfect → would have + past participle)'"),
            TeachingStep("student_practice", "student", "third_conditional_practice",
                        "Student: If I had studied, I __ (pass). If she had come, we __ (have fun)."),
            TeachingStep("teacher_model", "teacher", "wish_if_only",
                        "Teacher: 'I wish I knew the answer. (past tense for present wish). If only I had more time.'"),
            TeachingStep("student_practice", "student", "wish_practice",
                        "Student: I wish I __ (know) the answer. If only I __ (have) more money."),
            TeachingStep("teacher_feedback", "teacher", "correct_form",
                        "If 'I wish I know': 'Wish = unreal. Use past: I wish I knew.'"),
            TeachingStep("check_mastery", "teacher", "assess_unreal_past",
                        "Student uses third conditional and wish/if only correctly in 12 sentences",
                        success_criteria="10/12 correct"),
        ],
        mastery_criteria="uses third conditional and wish/if only for unreal situations correctly (80% accuracy)",
        prerequisites=["G8:3.1"]
    ),

    # --- Missing Grammar: Passive Causative (have/get something done) - G8 ---
    TeachingProcedure(
        sub_strand_code="3.3",
        sub_strand_name="Passive Causative (have/get something done) - Advanced",
        grade="G8",
        strand="language_use",
        procedure_type=ProcedureType.CONCEPT_FORMATION,
        learning_outcome="Learner uses have/get + object + past participle with modals and in complex sentences",
        steps=[
            TeachingStep("teacher_model", "teacher", "causative_with_modals",
                        "Teacher: 'I must have my car repaired. She should get her roof fixed. (modal + have/get + object + past participle)'"),
            TeachingStep("student_practice", "student", "causative_modal_practice",
                        "Student: You must have your car __ (service). We should get the roof __ (repair)."),
            TeachingStep("teacher_model", "teacher", "causative_passive",
                        "Teacher: 'The car was repaired. (passive) vs I had the car repaired. (causative)'"),
            TeachingStep("student_practice", "student", "causative_vs_passive",
                        "Student: The roof was repaired. / I had the roof repaired. (different focus)"),
            TeachingStep("check_mastery", "teacher", "assess_advanced_causative",
                        "Student uses have/get causative with modals and distinguishes from passive",
                        success_criteria="8/10 correct"),
        ],
        mastery_criteria="uses have/get causative with modals and distinguishes from passive voice",
        prerequisites=["G7:3.3"]
    ),

    # --- Missing Grammar: Unreal Past / Third Conditional / Wish - Mastery - G9 ---
    TeachingProcedure(
        sub_strand_code="3.2",
        sub_strand_name="Unreal Past / Mixed Conditionals / Wish & If Only - Mastery",
        grade="G9",
        strand="language_use",
        procedure_type=ProcedureType.CONCEPT_FORMATION,
        learning_outcome="Learner masters all conditional forms, mixed conditionals, and nuanced wish/if only expressions",
        steps=[
            TeachingStep("teacher_model", "teacher", "mixed_conditionals",
                        "Teacher: 'If I had taken that job, I would be living in Nairobi now. (past → present result)'"),
            TeachingStep("student_practice", "student", "mixed_conditional_practice",
                        "Student: If I had accepted, I would be working there now. If she were here, she would have helped."),
            TeachingStep("teacher_model", "teacher", "advanced_wish",
                        "Teacher: 'I wish you would stop. (annoyance). I wish I could have gone. (past regret).'"),
            TeachingStep("student_practice", "student", "advanced_wish_practice",
                        "Student: I wish you would listen. I wish I had studied harder. If only I hadn't said that."),
            TeachingStep("teacher_feedback", "teacher", "nuance_feedback",
                        "Teacher: 'Would = annoyance. Could have = past regret. Had = past counterfactual.'"),
            TeachingStep("check_mastery", "teacher", "assess_mastery_conditionals",
                        "Student uses mixed conditionals and nuanced wish/if only in 15 sentences",
                        success_criteria="12/15 correct"),
        ],
        mastery_criteria="masters all conditional forms, mixed conditionals, and nuanced wish/if only expressions",
        prerequisites=["G8:3.2"]
    ),

    # --- Missing Grammar: Advanced Subjunctive Mastery - G9 ---
    TeachingProcedure(
        sub_strand_code="3.3",
        sub_strand_name="Advanced Subjunctive Mastery (all forms, nuance, register)",
        grade="G9",
        strand="language_use",
        procedure_type=ProcedureType.CONCEPT_FORMATION,
        learning_outcome="Learner masters all subjunctive forms with appropriate register and nuance",
        steps=[
            TeachingStep("teacher_model", "teacher", "subjunctive_register",
                        "Teacher: 'Formal: I suggest that he go. Less formal: I suggest he goes. Subjunctive = formal.'"),
            TeachingStep("student_practice", "student", "register_choice",
                        "Student chooses: Formal letter: I recommend that he ___. Email to friend: I think he should ___."),
            TeachingStep("teacher_model", "teacher", "subjunctive_after_adjectives",
                        "Teacher: 'It is essential that he be present. It is important that she attend.'"),
            TeachingStep("student_practice", "student", "subjunctive_adjectives",
                        "Student: It is vital that he __ (attend). It is crucial that she __ (be) there."),
            TeachingStep("teacher_feedback", "teacher", "nuance_check",
                        "Teacher: 'Subjunctive = formal/academic. Indicative = informal. Choose by context.'"),
            TeachingStep("check_mastery", "teacher", "assess_subjunctive_mastery",
                        "Student uses all subjunctive forms with appropriate register in 12 contexts",
                        success_criteria="10/12 correct"),
        ],
        mastery_criteria="masters all subjunctive forms with appropriate register and nuance",
        prerequisites=["G8:3.2"]
    ),
]


# ============================================================
# G9 Procedures
# ============================================================

G9_PROCEDURES = [
    TeachingProcedure(
        sub_strand_code="1.1",
        sub_strand_name="Listening comprehension (mastery)",
        grade="G9",
        strand="listening_speaking",
        procedure_type=ProcedureType.GUIDED_DISCOVERY,
        learning_outcome="Learner synthesizes, evaluates, and responds critically to complex spoken discourse",
        steps=[
            TeachingStep("teacher_model", "teacher", "synthesize_evaluate",
                        "Teacher: 'Listen across sources. Compare. Evaluate credibility.'"),
            TeachingStep("student_practice", "student", "multi_source_analysis",
                        "Student listens to 3 perspectives on issue: compares, evaluates, synthesizes"),
            TeachingStep("teacher_feedback", "teacher", "challenge_synthesis",
                        "Probe: 'Which source most credible? Why? What's missing?'"),
            TeachingStep("student_practice", "student", "position_statement",
                        "Student delivers 2-min position with evidence from all sources"),
            TeachingStep("check_mastery", "teacher", "assess_mastery_listening",
                        "Student: synthesis + evaluation + evidenced position from 3 sources",
                        success_criteria="synthesis + evaluation + evidenced position"),
        ],
        mastery_criteria="synthesizes 3 perspectives, evaluates credibility, presents evidenced position",
        prerequisites=["G8:1.1"]
    ),
]


# ============================================================
# Registry
# ============================================================

ALL_PROCEDURES = {
    "PP1": PP1_PROCEDURES,
    "PP2": PP2_PROCEDURES,
    "G1": G1_PROCEDURES,
    "G2": G2_PROCEDURES,
    "G3": G3_PROCEDURES,
    "G4": G4_PROCEDURES,
    "G5": G5_PROCEDURES,
    "G6": G6_PROCEDURES,
    "G7": G7_PROCEDURES,
    "G8": G8_PROCEDURES,
    "G9": G9_PROCEDURES,
}


def get_procedures_for_grade(grade: str) -> List[TeachingProcedure]:
    return ALL_PROCEDURES.get(grade, [])


def get_procedure(sub_strand_code: str, grade: str) -> Optional[TeachingProcedure]:
    for p in ALL_PROCEDURES.get(grade, []):
        if p.sub_strand_code == sub_strand_code:
            return p
    return None


def export_all_procedures(output_path: str):
    """Export all procedures to JSON for use by dataset generator"""
    data = {}
    for grade, procedures in ALL_PROCEDURES.items():
        data[grade] = [p.to_dict() for p in procedures]
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    export_all_procedures("teaching_procedures.json")
    total = sum(len(p) for p in ALL_PROCEDURES.values())
    print(f"Exported {total} teaching procedures across {len(ALL_PROCEDURES)} grades")
    for grade, procs in ALL_PROCEDURES.items():
        print(f"  {grade}: {len(procs)} procedures")