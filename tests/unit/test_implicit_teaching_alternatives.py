"""Original implicit-language alternatives; no source mutation or grade certification."""
import json
import re
from pathlib import Path

from mentra.data.documents import load_documents

ROOT = Path(__file__).resolve().parents[2]
CANONICAL = ROOT / "datasets/curricula/english/academy_native_v05/documents.jsonl"
PROPOSALS = ROOT / "datasets/curricula/english/implicit_teaching_alternatives_v0.1.0/alternatives.jsonl"
FORMAL = re.compile(
    r"\b(?:nouns?|verbs?|pronouns?|adjectives?|adverbs?|word classes?|"
    r"grammar|grammatical|subject[-â€“ ]verb[-â€“ ]object|head noun|determiners?)\b",
    re.IGNORECASE,
)


def test_all_alternatives_link_to_immutable_train_sources():
    source = {x["id"]: x for x in load_documents(CANONICAL)}
    proposals = [json.loads(line) for line in PROPOSALS.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(proposals) == 12
    assert len({p["id"] for p in proposals}) == 12
    assert len({p["replaces_original_id"] for p in proposals}) == 12
    for p in proposals:
        original = source[p["replaces_original_id"]]
        assert original["sha256"] == p["replaces_original_sha256"]
        assert original["split"] == p["original_split"] == "train"
        assert original["stage"] == p["original_native_stage"] == "sentences"
        assert p["approved_for_training"] is False
        assert p["eligible_to_silently_replace_source"] is False
        assert p["source_text_preserved"] is True
        assert p["not_part_of_accepted_canonical_corpus"] is True
        assert not FORMAL.search(p["proposed_text"])
        assert "Worked answer:" in p["proposed_text"]
        assert "Try again:" in p["proposed_text"]
        assert p["proposed_text"] not in original["text"]
