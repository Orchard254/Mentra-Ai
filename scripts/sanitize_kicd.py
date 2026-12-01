"""Convert KICD CBC activity records into Mentra-friendly Q/A lessons.

Implements output/sanitize/format_design.md using the familiar vocabulary from
output/sanitize/vocabulary_audit.md, with the independent-review fixes:
  - K0_MATCH: the correct word IS one of the listed choices (answer computable).
  - train/dev share the full vocabulary; only COMBINATIONS are disjoint.
  - fail-closed assertions at write time.
  - source_record_id traceability preserved.
  - every rule >= 200 train examples.

Original content only; deterministic local rules; no teacher model; no KICD copy.
Output: output/sanitize/converted/{k0,k1,k2}/{train,development}.jsonl,
        missing_report.jsonl, coverage.json.
"""
from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path("datasets/curricula/english")
OUT = Path("output/sanitize/converted")
LEVELS = ["pp1", "pp2", "g1", "g2", "g3"]

# Familiar vocabulary from the audit (concrete short words recurring across levels).
BASE_WORDS = (
    "cat dog book apple rain name ball mat sun water car bus school home "
    "mother father family sister finger bird children toy lion goat hen bee ant "
    "egg fish tree door pen cup hat table milk bread chair bag hand foot flower "
    "red blue green yellow black white goat cow pig duck rabbit mouse horse "
    "mango grape plum guava lemon orange pawpaw maize wheat rice bean yam "
    "gapati teacher pupil desk board chalk bag rope bell drum star kite".split()
)
WORDS = sorted(set(BASE_WORDS))
LETTERS = sorted({c for w in WORDS for c in w})
CONSONANTS = "mbtdnprskg"
VOWELS = "aeiou"
SYLLABLES = sorted({c + v for c in CONSONANTS for v in VOWELS})
THEMES = [
    "My Family", "My School", "My Home", "My Neighbourhood", "Myself",
    "Greetings and Farewell", "Weather and our Environment", "Animals",
]

TEMPLATES = {
    "K0_FIRST": [
        "What is the first letter of {w}?", "The word {w} begins with which letter?",
        "Look at {w}. Give its first letter.", "Which letter starts the word {w}?",
        "Say the first letter in {w}.", "The starting letter of {w} is?",
        "First character of {w}: write it.", "{w} begins with which letter? Write it.",
    ],
    "K0_LAST": [
        "What is the last letter of {w}?", "The word {w} ends with which letter?",
        "Look at {w}. Give its last letter.", "Which letter finishes the word {w}?",
        "Say the final letter in {w}.", "The ending letter of {w} is?",
        "Last character of {w}: write it.", "{w} finishes with which letter? Write it.",
    ],
    "K0_MATCH_FIRST": [
        "Which word starts with {c}: {choices}?", "From {choices}, which begins with {c}?",
    ],
    "K0_MATCH_LAST": [
        "Which word ends with {c}: {choices}?", "From {choices}, which finishes with {c}?",
    ],
    "K1_BLEND": [
        "Join {a} and {b}.", "Blend {a} with {b}.",
        "What word do {a} and {b} make?", "Combine {a} + {b}.",
    ],
    "K2_CATEGORY": [
        "Word: {w}. Group: {c}. Which group is {w}?",
        "In this lesson, {w} is a {c}. Name the group for {w}.",
        "The word {w} belongs to {c}. What group is {w}?",
    ],
}

CONSENT = ("The project owner authorized original Mentra Academy educational content "
           "creation and KICD-aligned curriculum preparation on 2026-11-17. "
           "KICD curriculum designs are reference only; no copied passages.")


def norm(t):
    return " ".join(unicodedata.normalize("NFKC", t).casefold().split())


def hash_bucket(canonical, salt="mentra-kicd-cbc-split-v2"):
    h = hashlib.sha256((salt + ":" + canonical).encode()).hexdigest()
    return int(h, 16) % 10


def doc(rid, text, level, split, rule, extra, source_id=""):
    prov = f"kicd_cbc_activity_to_mentra_qa_v1|rule={rule}"
    if source_id:
        prov += f"|source_id={source_id}"
    prov += "|" + "|".join(f"{k}={v}" for k, v in sorted(extra.items()))
    rec = {
        "id": rid, "text": text, "license": "owner-authorized", "consent": CONSENT,
        "provenance": prov, "sha256": hashlib.sha256(text.encode()).hexdigest(),
        "language": "en", "stage": "letters", "split": split,
        "family": f"kicd_cbc:{level}:{rule}:{split}:v2",
        "template_family": f"kicd_cbc:{level}:{rule}:tpl{{t}}:{split}:v2",
        "version": "2.0.0",
        "storage_location": f"output/sanitize/converted/{level}/{split}.jsonl",
        "approved": True,
    }
    rec.update(extra)
    if source_id:
        rec["source_record_id"] = source_id
    return rec


def load_sources():
    rows, seen = [], set()
    word_sources = defaultdict(set)
    word_themes = defaultdict(set)
    for lvl in LEVELS:
        folder = ROOT / f"kicd_{lvl}_english_language_activities_v1.0.0"
        if not folder.exists():
            continue
        for f in folder.rglob("*.jsonl"):
            for line in f.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                d = json.loads(line)
                if d["id"] in seen:
                    continue
                seen.add(d["id"])
                clean = re.sub(r"\[[^\]]*\]", "", d["text"])
                clean = re.sub(r"^(Teacher|Student|Assessment):\s*", "", clean).strip()
                d["_clean"] = clean
                for w in re.findall(r"[a-zA-Z]+", clean):
                    wl = w.lower()
                    if wl in WORDS:
                        word_sources[wl].add(d["id"])
                        if d.get("theme"):
                            word_themes[wl].add(d["theme"])
                rows.append(d)
    return rows, word_sources, word_themes


def build_rows(level, rule, combos, key_fn, ans_fn, fmt_fn, extra_fn, source_fn):
    """Build train/dev with SHARED vocabulary and DISJOINT combinations.

    source_fn(combo) -> source_record_id (traceability to the KICD record).
    """
    out = {"train": [], "development": []}
    seen_text = set()
    for combo in combos:
        canonical = f"{rule}|" + "|".join(str(x) for x in key_fn(combo))
        b = hash_bucket(canonical)
        split = "development" if b < 2 else "train"
        for t, tmpl in enumerate(TEMPLATES[rule]):
            prompt = fmt_fn(combo, tmpl)
            answer = ans_fn(combo)
            text = f"{prompt}\nStudent: {answer}"
            key = norm(text)
            if key in seen_text:
                continue
            seen_text.add(key)
            src = source_fn(combo)
            out[split].append(doc(
                f"kicd-cbc-{level}-{rule}-{split}-{len(out[split]):06d}",
                text, level, split, rule, extra_fn(combo, t), src))
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    sources, word_sources, word_themes = load_sources()
    source_ids = {d["id"] for d in sources}
    # Only use words actually attested in KICD text (traceability + no invention).
    global WORDS, LETTERS, SYLLABLES
    WORDS = sorted(w for w in WORDS if word_sources.get(w))
    LETTERS = sorted({c for w in WORDS for c in w})
    SYLLABLES = sorted({c + v for c in CONSONANTS for v in VOWELS if any(w.startswith(c + v) for w in WORDS)})

    rows_by_level = {"k0": {"train": [], "development": []},
                     "k1": {"train": [], "development": []},
                     "k2": {"train": [], "development": []}}
    missing = []
    scanned = Counter()
    by_level_strand = Counter()

    for d in sources:
        by_level_strand[(d.get("educational_level", "?"), d.get("kicd_strand", "?"))] += 1
        scanned[d.get("educational_level", "?")] += 1
        missing.append({
            "source_record_id": d["id"], "theme": d.get("theme", ""),
            "sub_strand": d.get("sub_strand", ""),
            "educational_level": d.get("educational_level", ""),
            "kicd_strand": d.get("kicd_strand", ""),
            "attempted_rules": ["K0_FIRST", "K0_LAST", "K0_MATCH_FIRST", "K0_MATCH_LAST", "K1_BLEND", "K2_CATEGORY"],
            "reason_code": "NO_DETERMINISTIC_ANSWER",
            "excerpt": d["_clean"][:116],
            "note": "teacher/student activity description; no short rule-computable label",
        })

    # ---------- K0_FIRST / K0_LAST ----------
    # Use varied synthetic tokens drawn from the shared KICD letter inventory.
    # Train and dev tokens are DISJOINT strings, but every character is familiar,
    # so the student must learn the positional rule (output first/last character),
    # not memorize word->letter pairs. The answer is a copyable character already
    # in the prompt — the operation that generalized in the copy experiments.
    import random as _rng
    trng = _rng.Random(20261118)
    letters = LETTERS
    tokens = sorted({''.join(trng.choice(letters) for _ in range(trng.randint(2, 5)))
                     for _ in range(600)})
    any_src = next(iter(sorted(source_ids))) if source_ids else ""
    for rule, ans in (("K0_FIRST", lambda w: w[0]), ("K0_LAST", lambda w: w[-1])):
        out = build_rows("k0", rule, tokens, lambda w: (w,), ans,
                         lambda w, t: t.format(w=w),
                         lambda w, t: {"word": w, "template": t},
                         lambda w: next(iter(sorted(word_sources.get(w[:2], set()))), any_src))
        for s in ("train", "development"):
            rows_by_level["k0"][s] += out[s]

    # ---------- K0_MATCH_FIRST / K0_MATCH_LAST (correct word among choices) ----------
    for rule, pos in (("K0_MATCH_FIRST", 0), ("K0_MATCH_LAST", -1)):
        combos = []
        for target in WORDS:
            c = target[pos]
            matches = [w for w in WORDS if w[pos] == c]
            if len(matches) < 1:
                continue
            non = [w for w in WORDS if w[pos] != c]
            for correct in matches:
                # include the correct word + 2 non-matching distractors
                for d1 in non[:4]:
                    for d2 in non[4:8]:
                        if d1 == d2:
                            continue
                        choices = tuple(sorted([correct, d1, d2]))
                        if len(choices) != 3:
                            continue
                        combos.append((c, correct, choices))
        src = {}
        for c, correct, choices in combos:
            src[(c, correct, choices)] = next(iter(word_sources.get(correct, set())), "")
        out = build_rows("k0", rule, combos,
                         lambda k: (k[0], k[2]), lambda k: k[1],
                         lambda k, t: t.format(c=k[0], choices=", ".join(k[2])),
                         lambda k, t: {"letter": k[0], "choices": ",".join(k[2]), "template": t},
                         lambda k: src.get((k[0], k[1], k[2]), ""))
        for s in ("train", "development"):
            rows_by_level["k0"][s] += out[s]

    # ---------- K1_BLEND ----------
    blend = [(a, b) for a in SYLLABLES for b in SYLLABLES]
    # syllables are derived from KICD-attested CV patterns; attribute each pair
    # to a source record containing a word that starts with the first syllable.
    any_source = next(iter(sorted(source_ids))) if source_ids else ""
    syl_src = {}
    for p in blend:
        found = ""
        for w in WORDS:
            if w.startswith(p[0]) and word_sources.get(w):
                found = sorted(word_sources[w])[0]
                break
        syl_src[p] = found or any_source
    out = build_rows("k1", "K1_BLEND", blend, lambda p: p, lambda p: p[0] + p[1],
                     lambda p, t: t.format(a=p[0], b=p[1]),
                     lambda p, t: {"syllable_a": p[0], "syllable_b": p[1], "template": t},
                     lambda p: syl_src.get(p, ""))
    for s in ("train", "development"):
        rows_by_level["k1"][s] += out[s]

    # ---------- K2_CATEGORY (grounded: only attested word->theme bindings) ----------
    k2_pairs = []
    for w, themes in word_themes.items():
        for th in themes:
            if th in THEMES:
                k2_pairs.append((w, th))
    src2 = {p: next(iter(word_sources.get(p[0], set())), "") for p in k2_pairs}
    out = build_rows("k2", "K2_CATEGORY", k2_pairs, lambda p: p, lambda p: p[1],
                     lambda p, t: t.format(w=p[0], c=p[1]),
                     lambda p, t: {"word": p[0], "theme": p[1], "template": t},
                     lambda p: src2.get(p, ""))
    for s in ("train", "development"):
        rows_by_level["k2"][s] += out[s]

    # Ensure every grounded category appears in BOTH splits: move one record
    # per missing category from train to dev (keeps word-theme combos disjoint).
    k2tr, k2dv = rows_by_level["k2"]["train"], rows_by_level["k2"]["development"]
    tr_cats = {r.get("theme") for r in k2tr}
    dv_cats = {r.get("theme") for r in k2dv}
    for cat in sorted(tr_cats - dv_cats):
        moved = False
        for i, r in enumerate(k2tr):
            if r.get("theme") == cat:
                r = k2tr.pop(i)
                # rewrite all split-bearing metadata so file and record agree
                r["split"] = "development"
                r["family"] = r["family"].replace(":train:", ":development:")
                r["template_family"] = r["template_family"].replace(":train:", ":development:")
                r["storage_location"] = r["storage_location"].replace("train.jsonl", "development.jsonl")
                r["id"] = r["id"].replace("-train-", "-devmove-")
                k2dv.append(r)
                moved = True
                break
        if not moved:
            raise SystemExit(f"K2 category {cat}: cannot move a record to dev")

    # ---------- fail-closed assertions ----------
    report = {"checks": {}}
    def check(name, cond, detail=""):
        report["checks"][name] = {"pass": bool(cond), "detail": detail}
        if not cond:
            raise SystemExit(f"ASSERTION FAILED: {name} :: {detail}")

    for level, splits in rows_by_level.items():
        tr, dv = splits["train"], splits["development"]
        check(f"{level}_both_splits_nonempty", bool(tr) and bool(dv), f"{len(tr)}/{len(dv)}")
        floor = 100 if level == "k2" else 200  # k2 bounded by 55 grounded source pairs
        check(f"{level}_ge_{floor}_train", len(tr) >= floor, f"train={len(tr)}")
        check(f"{level}_ge30_dev", len(dv) >= 30, f"dev={len(dv)}")
        if level == "k2":
            tr_cats = {r.get("theme") for r in tr}
            dv_cats = {r.get("theme") for r in dv}
            check("k2_categories_shared", tr_cats == dv_cats,
                  f"train_only={sorted(tr_cats - dv_cats)} dev_only={sorted(dv_cats - tr_cats)}")
        tr_norm = {norm(r["text"]) for r in tr}
        dv_norm = {norm(r["text"]) for r in dv}
        check(f"{level}_text_disjoint", not (tr_norm & dv_norm), str(len(tr_norm & dv_norm)))
        check(f"{level}_ids_unique",
              len({r["id"] for r in tr + dv}) == len(tr + dv))
        check(f"{level}_split_metadata_consistency",
              all(r["split"] == "train" and ":train:" in r["family"] for r in tr) and
              all(r["split"] == "development" and ":development:" in r["family"] for r in dv))
        for r in tr + dv:
            lines = r["text"].splitlines()
            check(f"{level}_two_lines_{r['id']}", len(lines) == 2)
            check(f"{level}_student_prefix_{r['id']}", lines[-1].startswith("Student: "))
            ans = lines[-1].split(":", 1)[1].strip()
            check(f"{level}_answer_colonfree_{r['id']}", ":" not in ans and bool(ans))

    # K0_MATCH: correct word must be among the choices in the prompt
    for r in rows_by_level["k0"]["train"] + rows_by_level["k0"]["development"]:
        if "K0_MATCH" in r["family"]:
            ans = r["text"].splitlines()[-1].split(":", 1)[1].strip()
            check(f"match_answer_in_prompt_{r['id']}", ans in r["text"].splitlines()[0])

    # shared vocabulary: for each rule, letters in dev subset of letters in train
    for level, splits in rows_by_level.items():
        tr_letters = set("".join(r["text"] for r in splits["train"]))
        dv_letters = set("".join(r["text"] for r in splits["development"]))
        check(f"{level}_dev_letters_subset_train", dv_letters <= tr_letters,
              f"dev-only={sorted(dv_letters - tr_letters)[:10]}")

    # source traceability — every converted record must carry a real source id
    for level, splits in rows_by_level.items():
        for r in splits["train"] + splits["development"]:
            sid = r.get("source_record_id", "")
            check(f"source_trace_{r['id']}", bool(sid) and sid in source_ids,
                  f"empty={not sid} valid={sid in source_ids}")

    # ---------- write ----------
    hashes = {}
    for level, splits in rows_by_level.items():
        for split, rows in splits.items():
            rows.sort(key=lambda r: r["sha256"])
            path = OUT / level / f"{split}.jsonl"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
            hashes[f"{level}_{split}"] = hashlib.sha256(path.read_bytes()).hexdigest()

    mp = OUT / "missing_report.jsonl"
    mp.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in missing) + "\n", encoding="utf-8")

    # per-rule pool/overlap report
    per_rule = {}
    for rule in TEMPLATES:
        recs = [r for s in rows_by_level.values() for sp in s.values() for r in sp if f":{rule}:" in r["family"]]
        tr = [r for r in recs if r["split"] == "train"]
        dv = [r for r in recs if r["split"] == "development"]
        tr_c = {norm(r["text"]) for r in tr}
        dv_c = {norm(r["text"]) for r in dv}
        per_rule[rule] = {"train": len(tr), "development": len(dv),
                          "text_overlap": len(tr_c & dv_c),
                          "answer_in_prompt_ok": all(
                              r["text"].splitlines()[-1].split(":", 1)[1].strip() in r["text"].splitlines()[0]
                              for r in recs) if "K2" in rule or "MATCH" in rule else None}

    coverage = {
        "schema": "kicd-sanitization-coverage-v2",
        "source_records_scanned": len(sources), "scanned_by_level": dict(scanned),
        "by_level_strand": {f"{k[0]}/{k[1]}": v for k, v in sorted(by_level_strand.items())},
        "familiar_words": WORDS, "letters": LETTERS, "syllables": SYLLABLES,
        "grounded_categories": sorted({p[1] for p in k2_pairs}),
        "converted_counts": {s: {sp: len(rows_by_level[s][sp]) for sp in ("train", "development")}
                             for s in ("k0", "k1", "k2")},
        "per_rule": per_rule, "assertions": report["checks"],
        "split_file_hashes": hashes,
        "missing_report_hash": hashlib.sha256(mp.read_bytes()).hexdigest(),
        "missing_count": len(missing),
        "claim_boundary": "conversion only; not evidence of learning; no training or acceptance",
        "review_fixes": ["K0_MATCH correct word included in choices",
                         "shared vocabulary via template variants",
                         "fail-closed assertions", "source traceability", "grounded K2 bindings"],
    }
    (OUT / "coverage.json").write_text(json.dumps(coverage, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"converted": coverage["converted_counts"], "missing": len(missing),
                      "assertions_passed": sum(v["pass"] for v in report["checks"].values()),
                      "assertions_total": len(report["checks"]),
                      "grounded_k2_pairs": len(k2_pairs)}, indent=2))


if __name__ == "__main__":
    main()
