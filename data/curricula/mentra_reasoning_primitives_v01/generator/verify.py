#!/usr/bin/env python3
"""Independent verifier: re-solves every record from its prompt text alone and checks
hashes, ids, split disjointness and answer balance. Usage: python verify.py <package_root>"""
import collections, hashlib, json, re, sys

ORD = ["first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth"]
GREATER = {"larger", "taller", "heavier", "older", "faster"}
SMALLER = {"smaller", "shorter", "lighter", "younger", "slower"}
SUP_HI = {"largest", "tallest", "heaviest", "oldest", "fastest"}
SUP_LO = {"smallest", "shortest", "lightest", "youngest", "slowest"}


def solve(stage, p):
    if stage == "same_different":
        a, b = p.split(" compared with ")
        return "SAME" if a == b else "DIFFERENT"
    if stage == "matching":
        body, q = p.rsplit(". What matches ", 1)
        x = q[:-1]
        pairs = [s.split(" = ") for s in body.split(", ")]
        for k, v in pairs:
            if k == x:
                return v
        for k, v in pairs:
            if v == x:
                return k
    if stage == "position":
        m = re.fullmatch(r"What is last in (.*)\?", p)
        if m:
            return m.group(1).split(", ")[-1]
        m = re.fullmatch(r"What is (\w+) in (.*)\?", p)
        if m:
            return m.group(2).split(", ")[ORD.index(m.group(1))]
        m = re.fullmatch(r"Which position is (\S+) in (.*)\?", p)
        return ORD[m.group(2).split(", ").index(m.group(1))]
    if stage == "ordering":
        m = re.fullmatch(r"Arrange (.*) (?:from|in) (smallest to largest|largest to smallest|alphabetical order|reverse alphabetical order)\.", p)
        xs = m.group(1).split(", ")
        d = m.group(2)
        if d in ("smallest to largest", "largest to smallest"):
            return ", ".join(str(v) for v in sorted(map(int, xs), reverse=d.startswith("largest")))
        return ", ".join(sorted(xs, reverse=d.startswith("reverse")))
    if stage == "quantity":
        m = re.fullmatch(r"How many items: (.*)\?", p)
        if m:
            return str(len(m.group(1).split(" ")))
        m = re.fullmatch(r"How many (\S) in: (.*)\?", p)
        return str(m.group(2).split(" ").count(m.group(1)))
    if stage == "relationships":
        stm = re.findall(r"(\w+) is (\w+) than (\w+)\.", p)
        edges = set()
        for a, rel, b in stm:
            edges.add((a, b) if rel in GREATER else (b, a))
        ents = {x for e in edges for x in e}
        beats = {e: {y for (x, y) in edges if x == e} for e in ents}
        changed = True
        while changed:
            changed = False
            for e in ents:
                new = set(beats[e])
                for y in beats[e]:
                    new |= beats[y]
                if new != beats[e]:
                    beats[e], changed = new, True
        rank = sorted(ents, key=lambda e: -len(beats[e]))
        q = p.rsplit(". Which is ", 1)[1] if ". Which is " in p else p.rsplit(" Which is ", 1)[1]
        q = q.rstrip("?")
        if q == "in the middle":
            return rank[len(rank) // 2]
        if q in SUP_HI:
            return rank[0]
        if q in SUP_LO:
            return rank[-1]
    raise ValueError(p)


def main(root):
    seen, bad, tot = {}, 0, 0
    stats = collections.defaultdict(collections.Counter)
    for split in ("train", "dev", "test_length"):
        for line in open(f"{root}/{split}/reasoning_drills.jsonl", encoding="utf-8"):
            r = json.loads(line)
            tot += 1
            ok = solve(r["stage"], r["prompt"]) == r["answer"]
            ok &= hashlib.sha256(r["text"].encode()).hexdigest() == r["source_sha256"]
            ok &= r["text"] == f"Question: {r['prompt']}\nAnswer: {r['answer']}"
            ok &= r["prompt"] not in seen and r["id"] not in seen.values()
            seen[r["prompt"]] = r["id"]
            if not ok:
                bad += 1
                print("FAIL", r["id"], r["prompt"], "->", r["answer"])
            if split == "train":
                if r["stage"] in ("same_different", "quantity", "position"):
                    stats[r["stage"]][r["answer"]] += 1
                stats["levels:" + r["stage"]][r["level"]] += 1
    print(f"checked {tot} records, failures: {bad}, unique prompts across all splits: {len(seen)}")
    for k, v in stats.items():
        print(k, dict(sorted(v.items(), key=lambda kv: str(kv[0]))))
    return bad


if __name__ == "__main__":
    sys.exit(1 if main(sys.argv[1] if len(sys.argv) > 1 else "..") else 0)
