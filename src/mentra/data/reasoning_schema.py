"""Compatibility adapter for the canonical Appendix F2 Dataset 01 JSONL schema."""

from __future__ import annotations

import re


_HEADER = re.compile(r"(?im)^[ \t]*PHASE[ \t]+([1-5])[ \t]*(?:—|–|-|:)[ \t]*(.*?)[ \t]*$")
_PHASE6_HEADER = re.compile(r"(?im)^[ \t]*PHASE[ \t]+6\b")
_PHASE_OUTPUT = re.compile(r"(?im)^[ \t]*PHASE OUTPUT\b")
_LOOP_BACK = re.compile(r"(?i)\bloop[\s-]?back\b")
_SECOND_PASS = re.compile(r"(?i)\bsecond[\s-]+pass\b")
_PLACEHOLDER = re.compile(r"(?i)\[(?:TBD|INSERT\b)[^\]]*\]|\bTODO\b|lorem ipsum")
_NUMBER = re.compile(r"(?<!\w)[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?%?")


def _phase_number(number: str, heading: str) -> int:
    aliases = {
        1: {"TASK ANALYSIS", "INTENT RECOGNITION"},
        2: {"KNOWLEDGE CHECK", "CONCEPTUAL ANALYSIS"},
        3: {"STEP-BY-STEP REASONING"},
        4: {"COMPARATIVE ANALYSIS"},
        5: {"VALIDATION"},
    }
    index = int(number)
    normalized = heading.strip().upper().replace("–", "-")
    if normalized not in aliases[index]:
        raise ValueError("generated reasoning phase heading disagrees with the canonical phase mapping")
    return index


def _number_atoms(value: str) -> set[str]:
    return {match.group(0).replace(",", "") for match in _NUMBER.finditer(value)}


def _parse_internal_reasoning(value: str, *, template_version: str | None = None) -> list[tuple[str, str]]:
    """Parse Phases 1–5 without flattening chronological loop-back order."""
    from .reasoning import PHASES

    if not isinstance(value, str) or not value.strip() or _PHASE6_HEADER.search(value):
        raise ValueError("Appendix F2 internal_reasoning must contain Phases 1–5 only")
    value = value.strip()
    matches = list(_HEADER.finditer(value))
    if len(matches) < 5 or matches[0].start() != 0:
        raise ValueError("Appendix F2 internal_reasoning must begin with and contain all five internal phases")
    entries: list[tuple[str, str]] = []
    numbers: list[int] = []
    labelled_correction = False
    for index, match in enumerate(matches):
        heading = match.group(2)
        suffix = re.search(r"(?i)\s+\((first|second) pass\)$", heading)
        phase_number = _phase_number(match.group(1), heading[:suffix.start()] if suffix else heading)
        pass_name = suffix.group(1).casefold() if suffix else None
        if pass_name and phase_number not in (3, 4, 5):
            raise ValueError("pass labels are permitted only for phases 3–5")
        if pass_name == "first" and phase_number in numbers:
            raise ValueError("repeated phase cannot be labelled first pass")
        if pass_name == "second":
            if phase_number == 3:
                labelled_correction = (numbers[-1:] == [5] and 3 in numbers
                                       and bool(re.search(r"(?im)^\s*loop[\s-]?back\s*:[^\n]*\bsecond[\s-]+pass\b",
                                                          entries[-1][1])))
            expected_predecessors = {5 if phase_number == 3 else phase_number - 1}
            if template_version == "v2.5" and phase_number == 5:
                expected_predecessors.add(3)  # Recomparison may remain inapplicable (gold MENTRA-020).
            if not labelled_correction or phase_number not in numbers or numbers[-1] not in expected_predecessors:
                raise ValueError("second pass requires an explicit preceding validation loop-back and ordered correction")
        elif labelled_correction:
            raise ValueError("labelled second-pass correction must retain second-pass labels")
        numbers.append(phase_number)
        start = match.end()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(value)
        body = value[start:end].strip()
        # Native serialization uses the same legacy phase headings for every pass.
        # Preserve the explicit source header label in the body instead of dropping it.
        if pass_name == "second":
            body = "LOOP-BACK — SECOND PASS (source-labelled correction)\n" + body
        key = PHASES[phase_number - 1][0]
        entries.append((key, body))
    if labelled_correction and numbers[-3:] != [3, 4, 5] and not (
            template_version == "v2.5" and numbers[-2:] == [3, 5]):
        raise ValueError("labelled second-pass correction must complete phases 3–5")
    return entries


def normalize_generated_record(record: dict, *, split: str) -> dict:
    """Adapt Appendix F2 records to the single maintained V2 training contract.

    Legacy phase-map records pass through unchanged. F2 validation_review is checked
    then discarded; phase_sequence retains the chronological order of loop-backs.
    """
    if not isinstance(record, dict):
        raise ValueError("generated Dataset 01 record must be a JSON object")
    if "phases" in record:
        generated_fields = {
            "internal_reasoning", "final_output", "validation_review", "user_prompt"
        } & set(record)
        if generated_fields:
            raise ValueError("Dataset 01 record mixes legacy phase-map and Appendix F2 schemas")
        return record
    if split not in {"train", "development", "heldout_test"}:
        raise ValueError("unsupported generated Dataset 01 split")
    required = (
        "id", "dataset_version", "template_version", "task_type", "stress_case",
        "language_in", "language_out", "difficulty", "length_bucket",
        "user_prompt", "internal_reasoning", "final_output", "validation_review",
        "source_document",
    )
    if any(not isinstance(record.get(key), str) or not record[key].strip() for key in required):
        raise ValueError("Appendix F2 record is missing a required field")
    if record["template_version"] not in ("v2.4", "v2.5"):
        raise ValueError("unsupported Dataset 01 operational template version")
    if record["task_type"].casefold() not in {
        "calculation", "summary", "comparison", "plan", "explanation", "code",
        "translation", "support", "writing", "clarification", "multi-part",
    }:
        raise ValueError("Appendix F2 task_type is outside the canonical distribution")
    if record["difficulty"].casefold() not in {"easy", "medium", "hard"}:
        raise ValueError("Appendix F2 difficulty must be easy, medium or hard")
    if record["length_bucket"].casefold() not in {"short", "medium", "long"}:
        raise ValueError("Appendix F2 length_bucket must be short, medium or long")

    if {"record_id", "question", "phase_sequence", "phase_headings"} & record.keys():
        raise ValueError("mixed reasoning schemas")
    expected_prefix = "TEST-" if split == "heldout_test" else "MENTRA-"
    id_match = re.fullmatch(re.escape(expected_prefix) + r"(\d{3,})", record["id"])
    if not id_match or int(id_match.group(1)) < (28 if expected_prefix == "MENTRA-" else 1):
        raise ValueError("Appendix F2 record ID is outside its assigned MENTRA/TEST range")

    internal = record["internal_reasoning"]
    answer = record["final_output"]
    review = record["validation_review"]
    if "DATASET REVIEW ONLY" not in review.upper():
        raise ValueError("validation_review must be clearly marked DATASET REVIEW ONLY")
    if _REVIEW.search("\n".join((record["user_prompt"], internal, answer))):
        raise ValueError("validation_review leaked into model-supervised content")
    if _PLACEHOLDER.search("\n".join((record["user_prompt"], internal, answer, review))):
        raise ValueError("Appendix F2 record contains a placeholder")
    if (re.match(r"(?is)^\s*(?:PHASE\s+6\b|FINAL ANSWER\s*:|FINAL OUTPUT\s*:)", answer)
            or _PHASE_OUTPUT.search(answer)):
        raise ValueError("final_output must contain answer text alone, without a Phase 6 heading or PHASE OUTPUT marker")

    from .reasoning import PHASES

    phase_sequence = _parse_internal_reasoning(internal, template_version=record["template_version"])
    keys = [key for key, _ in PHASES]
    validate_passes([(keys.index(k), v) for k, v in phase_sequence] + [(5, answer)],
                    strict=True, template_version=record["template_version"])
    phases: dict[str, str] = {}
    for key, body in phase_sequence:
        phases[key] = phases.get(key, "") + ("\n\n" if key in phases else "") + body
    source_numbers = _number_atoms(
        "\n".join((record["user_prompt"], phases["step_by_step_reasoning"], phases["validation"]))
    )
    if not _number_atoms(answer) <= source_numbers:
        raise ValueError("a numeric literal in final_output is not supported by the prompt or Phases 3/5")
    phases[PHASES[-1][0]] = answer.strip()
    phase_sequence.append((PHASES[-1][0], answer.strip()))
    return {
        "record_id": record["id"],
        "question": record["user_prompt"],
        "source_document": record["source_document"],
        "domain": str(record.get("domain") or record.get("subject_domain") or "general_reasoning"),
        "phases": phases,
        "phase_sequence": [{"key": key, "body": body} for key, body in phase_sequence],
        "phase_headings": {key: label.upper() for key, label in PHASES},
        "generation_metadata": {
            key: record[key]
            for key in (
                "dataset_version", "template_version", "task_type", "stress_case",
                "language_in", "language_out", "difficulty", "length_bucket",
            )
        },
    }


_REVIEW = re.compile(r"(?i)\b(?:DATASET\s+REVIEW\s+ONLY|validation_review)\b")
_STRUCTURE = re.compile(
    r"(?im)^[ \t#*>_-]*(?:phase\s+\d+\b|(?:intent recognition|task analysis|knowledge check|"
    r"conceptual analysis|step-by-step reasoning|comparative analysis|validation|final answer|"
    r"final output|internal_reasoning|final_output)\s*[:：])"
)


def _unexpected_structure(body: str, phase: int) -> bool:
    for match in _STRUCTURE.finditer(body):
        # Operational template's sentence-case knowledge check is a checklist
        # sublabel in Phase 2/5, not a second phase heading. Exact canonical
        # headings, numbered phases and all final-output markers stay forbidden.
        if phase in (1, 4) and match.group(0).strip() == "Knowledge check:":
            continue
        return True
    return False


def validate_passes(passes: list[tuple[int, str]], *, strict: bool = False,
                    template_version: str | None = None) -> None:
    """Validate structure, not semantic handoffs; preserve the legacy v2.4 contract."""
    if template_version not in (None, "v2.4", "v2.5"):
        raise ValueError("unsupported operational template version")
    marker_free = template_version == "v2.5"
    if marker_free:
        strict = True
        sequence = [phase for phase, _ in passes]
        if sequence not in ([0, 1, 2, 3, 4, 5], [0, 1, 2, 3, 4, 2, 3, 4, 5],
                            [0, 1, 2, 3, 4, 2, 4, 5]):
            raise ValueError("v2.5 requires six phases or an ordered complete correction pass with revalidation")
        if len(sequence) > 6 and not (_LOOP_BACK.search(passes[4][1]) and
                                      _SECOND_PASS.search(passes[4][1])):
            raise ValueError("v2.5 correction requires a preceding validation loop-back and second pass")
    else:
        strict = strict or template_version == "v2.4" or len(passes) > 6 or any(
            _PHASE_OUTPUT.search(body) for _, body in passes)
    expected = 0
    for phase, body in passes:
        if type(phase) is not int or phase not in range(6) or not body.strip():
            raise ValueError("invalid or empty reasoning phase")
        if expected == phase:
            expected += 1
        elif phase in (2, 3, 4) and phase < expected < 6:
            if not _LOOP_BACK.search(body) or not _SECOND_PASS.search(body):
                raise ValueError("repeated phases 3–5 must be labelled as a loop-back and second pass")
        else:
            raise ValueError("reasoning phases must first appear in exact order")
        if _REVIEW.search(body) or ((strict or phase == 5) and _unexpected_structure(body, phase)):
            raise ValueError("unexpected review or phase heading in reasoning body")
        if phase == 5:
            if re.search(r"(?i)\bPHASE\s+OUTPUT\b", body):
                raise ValueError("final_output must contain answer text alone")
        elif marker_free:
            if _PHASE_OUTPUT.search(body):
                raise ValueError("v2.5 prohibits PHASE OUTPUT marker lines")
        elif strict:
            lines = body.strip().splitlines()
            if (len(lines) < 2 or len(_PHASE_OUTPUT.findall(body)) != 1
                    or not re.fullmatch(r"PHASE OUTPUT[ \t]+\S.*", lines[-1].strip(), re.I)):
                raise ValueError("each internal phase requires one trailing non-empty PHASE OUTPUT line")
    if expected != 6:
        raise ValueError("incomplete six-phase trajectory")


def render_final_output(trajectory: str, *, strict: bool = False,
                        template_version: str | None = None) -> str:
    """Return Phase 6 only; permit explicitly labelled Phase 3–5 loop-back passes."""
    from .reasoning import PHASES

    if not isinstance(trajectory, str) or not trajectory.strip():
        raise ValueError("incomplete six-phase trajectory; final output withheld")
    labels = [label for _, label in PHASES]
    alternatives = "|".join(re.escape(label) for label in labels)
    pattern = re.compile(r"^(" + alternatives + r"):[ \t]*$", re.MULTILINE)
    headings = list(pattern.finditer(trajectory))

    if template_version == "v2.5" and (not headings or headings[0].start() != 0):
        raise ValueError("incomplete six-phase trajectory; final output withheld")
    passes = []
    for index, match in enumerate(headings):
        end = headings[index + 1].start() if index + 1 < len(headings) else len(trajectory)
        passes.append((labels.index(match.group(1)), trajectory[match.end():end].strip()))
    try:
        validate_passes(passes, strict=strict, template_version=template_version)
    except ValueError as error:
        raise ValueError(f"{error}; final output withheld") from error
    return passes[-1][1]

