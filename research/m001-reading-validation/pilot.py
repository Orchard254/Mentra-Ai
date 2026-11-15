"""Frozen M001-R0 engineered memory test; not a learned neural benchmark."""
from __future__ import annotations
import json
import random
import statistics
import tempfile
from collections import Counter
from pathlib import Path
from mentra.memory.continual import ReadingMemory, tokenize, spans, retained_token_coverage

PERSON = ["Kelda", "Naru", "Fram", "Ivon", "Meza", "Soru", "Belin", "Trupo", "Emsa", "Zern"]
OBJECT = ["copper lantern", "silver compass", "dried berries", "woven basket", "blue helmet", "stone tablet", "wooden flute", "glass jar", "yellow scarf", "cotton blanket"]
PLACE = ["northern shed", "western bridge", "small orchard", "old mill", "green tower", "river crossing", "market entrance", "farm gate", "hilltop cabin", "train platform"]
FORMS = [
    "According to the field ledger, {p} carried a {o} toward the {q}.",
    "During the afternoon, a written log recorded that {p} placed the {o} by the {q}.",
    "The observer wrote that {p} did not move the {o} toward the {q}.",
    'On an advertising poster, the words "{p} stores the {o} near the {q}" were printed.',
    "While other visitors were speaking, {p} inspected the {o} beside the {q}.",
    "This was only a claim: the {o} belonged to {p} at the {q}.",
    "Before the evening arrived, {p} removed the {o} from the {q}.",
]


def document(seed: int) -> str:
    r = random.Random(seed)
    rows = ["# The regional field diary", "# Inventory and eyewitness notes"]
    for n in range(20):
        p = r.choice(PERSON)
        o = r.choice(OBJECT)
        q = r.choice(PLACE)
        rows.append(FORMS[(seed + n) % len(FORMS)].format(p=p, o=o, q=q))
    return "\n".join(rows)


def word_coverage(text, note_lists):
    count, total = retained_token_coverage(text, note_lists)
    return round(count / total, 6) if total else 0.0


def analyze(seed: int) -> dict:
    text = document(seed)
    obs_words = [tokenize(sentence) for _,_,sentence in spans(text)]
    with tempfile.TemporaryDirectory() as tmp:
        mem = ReadingMemory(Path(tmp) / "ledger.sqlite")
        stored = mem.read(text, str(seed), "reading / retaining unfamiliar field notes")
        before = [r["memory"] for r in mem.recall(str(seed))]
        # Both passive and reviewed control use up to five remembered tokens per sentence.
        passive = [words[:5] for words in obs_words]
        random_selection = []
        r = random.Random(531 + seed)
        for words in obs_words:
            kept = words[:4]
            if len(words) > 4:
                kept += [r.choice(words[4:])]
            random_selection.append(kept)
        prior = word_coverage(text, before)
        review = mem.review(str(seed))
        after = [r["memory"] for r in mem.recall(str(seed))]
        proposals = mem.discover(str(seed))
        assert mem.read(text, str(seed))["reimported"] is True
        assert all("status" in r and r["status"].startswith("partial") for r in mem.recall(str(seed)))
        return {
            "seed": seed, "observations": stored["observations"],
            "first_pass_4_words": prior,
            "active_review_5_words": word_coverage(text, after),
            "passive_first_5_words": word_coverage(text, passive),
            "random_extra_word_5_words": word_coverage(text, random_selection),
            "full_source_oracle": 1.0,
            "provisional_pattern_proposals": len(proposals),
            "source_gaps_repaired": review["gaps_repaired"],
            "source_sha256": stored["sha256"],
        }


def main(output: Path):
    all_rows = [analyze(seed) for seed in list(range(12, 18)) + list(range(200, 206))]
    results = {
        "protocol": "research/m001-reading-validation/PROTOCOL.md",
        "study": "M001-R0, algorithmic token memory engineering diagnostic",
        "neural_learning": False,
        "sets": {"development": all_rows[:6], "fresh_same_family": all_rows[6:]},
        "average": {key: round(statistics.mean(row[key] for row in all_rows),6)
                    for key in ["first_pass_4_words", "active_review_5_words", "passive_first_5_words",
                                "random_extra_word_5_words", "full_source_oracle"]},
        "total_observations": sum(r["observations"] for r in all_rows),
        "claims": {"active_recall_only_uses_compact_notes": True,
                   "review_can_read_source": True,
                   "knowledge_or_semantics_learned": False,
                   "proposals_are_validated_truth": False,
                   "random_control_equal_storage_budget": True},
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf8")
    print(json.dumps({"averages":results["average"],"n":results["total_observations"]},indent=2))

if __name__ == "__main__":
    main(Path(__file__).with_name("RESULTS.json"))