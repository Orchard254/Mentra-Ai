"""Compositional phrasing generator for multi-char copy task.

Generates 100+ prompt structures by composing:
  verb × string position × trailing words × punctuation

Structure families (for held-out evaluation):
  - "as_is" family: trailing words = ["as is"]
  - "exactly" family: trailing words = ["exactly", "as exactly written", "word for word"]
  - "please" family: trailing words = ["please", "if you please"]
  - "verbatim" family: verb = ["repeat"], trailing = ["verbatim", "exactly as written"]
  - "position_prefix" family: string before verb vs after verb
  - etc.

Hold out whole structure families, not just individual strings or verbs.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class StringPosition(Enum):
    """Where the string appears in the prompt."""
    AFTER_VERB = "after_verb"       # Verb {w}...
    BEFORE_VERB = "before_verb"     # {w} ...verb...
    QUOTED = "quoted"               # Verb '{w}'... or Verb "{w}"...
    COLON = "colon"                 # Verb: {w}...
    ARROW = "arrow"                 # Verb {w} -> {w}
    DUPLICATED = "duplicated"       # {w}... {w}...
    END = "end"                     # ... {w}
    START = "start"                 # {w} ...verb...


class TrailingWords(Enum):
    """Trailing words after the string."""
    NONE = "none"
    AS_IS = "as_is"                 # "as is"
    EXACTLY = "exactly"             # "exactly"
    VERBATIM = "verbatim"           # "verbatim"
    PLEASE = "please"               # "please"
    WORD_FOR_WORD = "word_for_word" # "word for word"
    AS_WRITTEN = "as_written"       # "as written"
    EXACT_COPY = "exact_copy"       # "exact copy"
    UNCHANGED = "unchanged"         # "unchanged"
    NO_CHANGES = "no_changes"       # "no changes"


class Punctuation(Enum):
    """Ending punctuation."""
    PERIOD = "period"               # .
    QUESTION = "question"           # ?
    EXCLAMATION = "exclamation"     # !
    NONE = "none"                   # no punctuation
    COMMA = "comma"                 # ,


class Verb(Enum):
    """Action verb."""
    COPY = "copy"
    REPEAT = "repeat"
    WRITE = "write"
    TRANSCRIBE = "transcribe"
    REPRODUCE = "reproduce"
    DUPLICATE = "duplicate"
    OUTPUT = "output"
    ECHO = "echo"
    TYPE = "type"
    PRODUCE = "produce"
    REWRITE = "rewrite"
    MAKE_COPY = "make_copy"         # "Make an exact copy of"


@dataclass(frozen=True)
class PhrasingTemplate:
    """A compositional phrasing template."""
    verb: Verb
    string_position: StringPosition
    trailing_words: TrailingWords
    punctuation: Punctuation
    structure_family: str = ""      # For held-out evaluation grouping

    def format(self, w: str) -> str:
        """Format the template with a string."""
        v = _VERB_STRINGS[self.verb]
        
        # Build the core based on string position
        if self.verb == Verb.MAKE_COPY:
            core = f"Make an exact copy of {w}"
        elif self.string_position == StringPosition.AFTER_VERB:
            core = f"{v} {w}"
        elif self.string_position == StringPosition.BEFORE_VERB:
            core = f"{w} {v}"
        elif self.string_position == StringPosition.QUOTED:
            core = f"{v} '{w}'"
        elif self.string_position == StringPosition.COLON:
            core = f"{v}: {w}"
        elif self.string_position == StringPosition.ARROW:
            core = f"{v} {w} -> {w}"
        elif self.string_position == StringPosition.DUPLICATED:
            core = f"{w} {v} {w}"
        elif self.string_position == StringPosition.END:
            core = f"{v} {w}"
        elif self.string_position == StringPosition.START:
            core = f"{w} {v}"
        else:
            core = f"{v} {w}"
        
        # Add trailing words
        trailing = _TRAILING_STRINGS[self.trailing_words]
        if trailing:
            if self.string_position in (StringPosition.BEFORE_VERB, StringPosition.START, StringPosition.DUPLICATED):
                # For before-verb positions, trailing goes at end
                core = f"{core} {trailing}"
            else:
                core = f"{core} {trailing}"
        
        # Add punctuation
        punct = _PUNCTUATION_STRINGS[self.punctuation]
        return f"{core}{punct}"


# String representations
_VERB_STRINGS = {
    Verb.COPY: "Copy",
    Verb.REPEAT: "Repeat",
    Verb.WRITE: "Write",
    Verb.TRANSCRIBE: "Transcribe",
    Verb.REPRODUCE: "Reproduce",
    Verb.DUPLICATE: "Duplicate",
    Verb.OUTPUT: "Output",
    Verb.ECHO: "Echo",
    Verb.TYPE: "Type",
    Verb.PRODUCE: "Produce",
    Verb.REWRITE: "Rewrite",
    Verb.MAKE_COPY: "Make an exact copy of",
}

_TRAILING_STRINGS = {
    TrailingWords.NONE: "",
    TrailingWords.AS_IS: "as is",
    TrailingWords.EXACTLY: "exactly",
    TrailingWords.VERBATIM: "verbatim",
    TrailingWords.PLEASE: "please",
    TrailingWords.WORD_FOR_WORD: "word for word",
    TrailingWords.AS_WRITTEN: "as written",
    TrailingWords.EXACT_COPY: "exact copy",
    TrailingWords.UNCHANGED: "unchanged",
    TrailingWords.NO_CHANGES: "no changes",
}

_PUNCTUATION_STRINGS = {
    Punctuation.PERIOD: ".",
    Punctuation.QUESTION: "?",
    Punctuation.EXCLAMATION: "!",
    Punctuation.NONE: "",
    Punctuation.COMMA: ",",
}


# Structure families for held-out evaluation
STRUCTURE_FAMILIES = {
    "as_is": [TrailingWords.AS_IS],
    "exactly": [TrailingWords.EXACTLY, TrailingWords.AS_WRITTEN, TrailingWords.WORD_FOR_WORD],
    "please": [TrailingWords.PLEASE],
    "verbatim": [TrailingWords.VERBATIM],
    "exact_copy": [TrailingWords.EXACT_COPY],
    "unchanged": [TrailingWords.UNCHANGED, TrailingWords.NO_CHANGES],
    "no_trailing": [TrailingWords.NONE],
    "arrow": [TrailingWords.NONE],  # arrow structure uses ARROW position
    "duplicated": [TrailingWords.NONE],  # duplicated structure
    "quoted": [TrailingWords.NONE],  # quoted structure
    "colon": [TrailingWords.NONE],  # colon structure
    "before_verb": [TrailingWords.NONE],  # string before verb
}


def generate_all_templates() -> list[PhrasingTemplate]:
    """Generate all compositional phrasing templates (100+ structures).
    
    Composes: verb × string position × trailing words × punctuation
    """
    templates = []
    
    verbs = list(Verb)
    positions = list(StringPosition)
    trailings = list(TrailingWords)
    punctuations = list(Punctuation)
    
    for verb in verbs:
        for pos in positions:
            for trailing in trailings:
                for punct in punctuations:
                    # Skip invalid combinations
                    if verb == Verb.MAKE_COPY and pos != StringPosition.AFTER_VERB:
                        continue  # "Make an exact copy of {w}" only works with after-verb
                    
                    # Determine structure family
                    family = _get_structure_family(verb, pos, trailing)
                    
                    templates.append(PhrasingTemplate(
                        verb=verb,
                        string_position=pos,
                        trailing_words=trailing,
                        punctuation=punct,
                        structure_family=family,
                    ))
    
    return templates


def _get_structure_family(verb: Verb, pos: StringPosition, trailing: TrailingWords) -> str:
    """Assign a structure family for held-out evaluation."""
    if trailing == TrailingWords.AS_IS:
        return "as_is"
    if trailing in (TrailingWords.EXACTLY, TrailingWords.AS_WRITTEN, TrailingWords.WORD_FOR_WORD):
        return "exactly"
    if trailing == TrailingWords.PLEASE:
        return "please"
    if trailing == TrailingWords.VERBATIM:
        return "verbatim"
    if trailing == TrailingWords.EXACT_COPY:
        return "exact_copy"
    if trailing in (TrailingWords.UNCHANGED, TrailingWords.NO_CHANGES):
        return "unchanged"
    if pos == StringPosition.ARROW:
        return "arrow"
    if pos == StringPosition.DUPLICATED:
        return "duplicated"
    if pos == StringPosition.QUOTED:
        return "quoted"
    if pos == StringPosition.COLON:
        return "colon"
    if pos in (StringPosition.BEFORE_VERB, StringPosition.START):
        return "before_verb"
    return "no_trailing"


def all_families(template: PhrasingTemplate) -> set[str]:
    """ALL structure-family memberships of a template (not just one).

    A template can belong to two families (e.g. verb `write` + `quoted` + `as_is`).
    Leakage checks must test membership in ANY family, not a single assigned label.
    """
    fams = {template.structure_family}
    t = template.trailing_words
    p = template.string_position
    if t == TrailingWords.AS_IS:
        fams.add("as_is")
    if t in (TrailingWords.EXACTLY, TrailingWords.AS_WRITTEN, TrailingWords.WORD_FOR_WORD):
        fams.add("exactly")
    if t == TrailingWords.PLEASE:
        fams.add("please")
    if t == TrailingWords.VERBATIM:
        fams.add("verbatim")
    if t == TrailingWords.EXACT_COPY:
        fams.add("exact_copy")
    if t in (TrailingWords.UNCHANGED, TrailingWords.NO_CHANGES):
        fams.add("unchanged")
    if p == StringPosition.ARROW:
        fams.add("arrow")
    if p == StringPosition.DUPLICATED:
        fams.add("duplicated")
    if p == StringPosition.QUOTED:
        fams.add("quoted")
    if p == StringPosition.COLON:
        fams.add("colon")
    if p in (StringPosition.BEFORE_VERB, StringPosition.START):
        fams.add("before_verb")
    if t == TrailingWords.NONE:
        fams.add("no_trailing")
    return fams


# Families whose answer is NOT unambiguously defined; keep only if caller defines
# expected output explicitly. `duplicated` (string appears twice) risks w vs w w.
AMBIGUOUS_FAMILIES = {"duplicated"}


def generate_structure_family(family: str, w: str = "{w}") -> list[str]:
    """Generate all phrasings in a specific structure family."""
    templates = generate_all_templates()
    return [t.format(w) for t in templates if family in all_families(t)]


def assert_no_leakage(
    training_templates: list[PhrasingTemplate],
    held_out_families: set[str],
    eval_templates: Optional[list[str]] = None,
    training_template_strings: Optional[list[str]] = None,
) -> None:
    """Raise if any training template belongs to any held-out family or eval template.

    - no training template may have ANY family in `held_out_families`
    - no training template string may equal any held-out eval template string
    """
    held_out_families = set(held_out_families)
    for t in training_templates:
        overlap = all_families(t) & held_out_families
        if overlap:
            raise AssertionError(
                f"held-out family leakage: {t.format('{w}')!r} in {sorted(overlap)}"
            )
    if eval_templates is not None:
        eval_set = {s.strip() for s in eval_templates}
        train_strings = training_template_strings or [t.format("{w}") for t in training_templates]
        for s in train_strings:
            if s.strip() in eval_set:
                raise AssertionError(f"eval template leaked into training: {s!r}")


def generate_training_phrasings(
    n: int = 100,
    seed: int = 42,
    held_out_families: Optional[set[str]] = None,
) -> list[str]:
    """Generate N training phrasing templates, excluding held-out structure families.
    
    Args:
        n: Number of phrasings to generate
        seed: Random seed
        held_out_families: Structure families to hold out (e.g., {"as_is", "exactly"})
    
    Returns:
        List of phrasing templates with {w} placeholder
    """
    if held_out_families is None:
        held_out_families = set()
    
    rng = random.Random(seed)
    templates = generate_all_templates()
    
    # Filter out held-out families: exclude templates in ANY held-out family
    available = [t for t in templates if not (all_families(t) & held_out_families)]
    
    if len(available) < n:
        # Generate enough by sampling with replacement
        chosen = available[:] + [rng.choice(available) for _ in range(n - len(available))]
        assert_no_leakage(chosen, held_out_families)
        return [t.format("{w}") for t in chosen][:n]
    
    sampled = rng.sample(available, n)
    assert_no_leakage(sampled, held_out_families)
    return [t.format("{w}") for t in sampled]


def generate_heldout_eval(
    families: list[str],
    strings_per_phrasing: int = 100,
    seed: int = 42,
) -> list[dict]:
    """Generate held-out evaluation set for specific structure families.
    
    Args:
        families: List of structure families to hold out (e.g., ["as_is", "exactly"])
        strings_per_phrasing: Number of test strings per phrasing
        seed: Random seed
    
    Returns:
        List of dicts with 'phrasing', 'string', 'family' keys
    """
    rng = random.Random(seed)
    letters = "abcdefghijklmnopqrstuvwxyz"
    
    def rand_str(length):
        return ''.join(rng.choice(letters) for _ in range(length))
    
    eval_rows = []
    templates = generate_all_templates()
    
    for family in families:
        family_templates = [t for t in templates if t.structure_family == family]
        for t in family_templates:
            for _ in range(strings_per_phrasing):
                w = rand_str(rng.randint(2, 8))
                eval_rows.append({
                    'phrasing': t.format(w),
                    'string': w,
                    'family': family,
                    'verb': t.verb.value,
                    'position': t.string_position.value,
                    'trailing': t.trailing_words.value,
                    'punctuation': t.punctuation.value,
                })
    
    return eval_rows


def main():
    """Print statistics about generated phrasings."""
    templates = generate_all_templates()
    print(f"Total templates generated: {len(templates)}")
    print(f"Unique phrasings (with {{w}}): {len(set(t.format('{w}') for t in templates))}")
    
    # Count by structure family
    from collections import Counter
    family_counts = Counter(t.structure_family for t in templates)
    print(f"\nStructure families ({len(family_counts)}):")
    for family, count in sorted(family_counts.items()):
        print(f"  {family}: {count}")
    
    # Count by verb
    verb_counts = Counter(t.verb.value for t in templates)
    print(f"\nVerbs ({len(verb_counts)}):")
    for verb, count in sorted(verb_counts.items()):
        print(f"  {verb}: {count}")
    
    # Count by position
    pos_counts = Counter(t.string_position.value for t in templates)
    print(f"\nString positions ({len(pos_counts)}):")
    for pos, count in sorted(pos_counts.items()):
        print(f"  {pos}: {count}")
    
    # Count by trailing
    trail_counts = Counter(t.trailing_words.value for t in templates)
    print(f"\nTrailing words ({len(trail_counts)}):")
    for trail, count in sorted(trail_counts.items()):
        print(f"  {trail}: {count}")
    
    # Show samples
    print(f"\nSample phrasings:")
    for t in templates[:10]:
        print(f"  {t.format('test')}")
    
    # Show held-out families
    print(f"\n'as_is' family samples:")
    for s in generate_structure_family("as_is", "test")[:5]:
        print(f"  {s}")
    
    print(f"\n'exactly' family samples:")
    for s in generate_structure_family("exactly", "test")[:5]:
        print(f"  {s}")


if __name__ == '__main__':
    main()
