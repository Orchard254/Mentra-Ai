"""Manual mixed-style negative packet; not a sealed natural language exam."""
from mentra.memory.continual import ReadingMemory, connect

NEGATIVE_PACKET = '''# Reading comprehension warnings
The calf is near the animal poster at the road.
The poster says "The calf is an animal" but that is printed advertising.
The vehicle is not an animal in the author's example.
An animal is a type of calf was the deliberately reversed statement.
The first report claimed that Solin delivered a sealed box to Maro.
A different witness stated that Maro delivered a sealed box to Solin.
It is not true that Solin transported a box to Maro.
The phrase "a cow drives a bus" appeared inside a fiction book.
The chart mentioned a cow and a tractor side by side.
The goat consumed grass in the meadow before sunrise.
The cow fed on grass at the same meadow after sunrise.
A witness copied the poster but did not verify its contents.'''


def test_manual_negative_packet_preserves_distinct_sources(tmp_path):
    memory = ReadingMemory(tmp_path / "safety.sqlite")
    result = memory.read(NEGATIVE_PACKET, "independent-negative-packet", purpose="read claims carefully")
    assert result["observations"] == 12
    rows = [memory.inspect(r["id"]) for r in memory.recall("independent-negative-packet")]
    assert rows[0]["signals"]["asserted_fact"] == "unverified"
    assert rows[1]["signals"]["quotation_cue"]
    assert rows[2]["signals"]["negation_cue"]
    assert rows[6]["signals"]["negation_cue"]
    assert rows[7]["signals"]["quotation_cue"]
    assert "Solin delivered" in rows[4]["original"]
    assert "Maro delivered" in rows[5]["original"]
    memory.review("independent-negative-packet")
    memory.discover("independent-negative-packet", minimum_shared=1)
    with connect(tmp_path / "safety.sqlite") as db:
        assert db.execute("SELECT COUNT(*) FROM proposals WHERE state='validated'").fetchone()[0] == 0
    # This is NOT proof a model understands negation, merely that all are unverified.