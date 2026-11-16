#!/usr/bin/env python3
"""Mentra reasoning-primitives dataset generator (programmatic, deterministic).

Every answer is computed by code, never written by hand.
Usage: python generate.py --out .. --seed 1337 --train 4000 --dev 400 --test 400
"""
import argparse, hashlib, json, os, random, string

SYMS = ["●", "■", "▲", "★", "◆", "♥"]
COLORS = ["red", "blue", "green", "yellow", "orange", "purple", "pink", "brown", "black", "white", "grey"]
ANIMALS = ["cat", "dog", "hen", "cow", "goat", "sheep", "fish", "bird", "frog", "duck", "lion", "zebra"]
FRUITS = ["mango", "apple", "banana", "pawpaw", "lemon", "guava", "melon", "grape", "peach", "plum"]
WORDS = ["sun", "moon", "tree", "book", "pen", "cup", "door", "road", "bag", "hat", "boat", "rain",
         "star", "bell", "farm", "milk", "rice", "shoe", "lamp", "desk", "bread", "river", "chair", "stone"]
NAMES = ["Amina", "Brian", "Chebet", "Dennis", "Esther", "Faith", "Gitau", "Halima", "Ian", "Juma",
         "Kamau", "Lucy", "Mwangi", "Njeri", "Omondi", "Purity", "Quincy", "Rehema", "Salim", "Tabitha"]
ORD = ["first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth"]
REL = [("larger", "smaller", "largest", "smallest"), ("taller", "shorter", "tallest", "shortest"),
       ("heavier", "lighter", "heaviest", "lightest"), ("older", "younger", "oldest", "youngest"),
       ("faster", "slower", "fastest", "slowest")]


# ---------- 1. same / different ----------
def gen_sd(rng, lv, same=None):
    kinds = ["num", "letter", "word", "color", "shape"] + (["str"] if lv >= 2 else [])
    kind = rng.choice(kinds)

    def draw():
        if kind == "num":
            return str(rng.randint(0, {1: 9, 2: 99, 3: 999, 4: 99999}[lv]))
        if kind == "letter":
            return rng.choice(string.ascii_letters)
        if kind == "word":
            return rng.choice(WORDS)
        if kind == "color":
            return rng.choice(COLORS)
        if kind == "shape":
            return rng.choice(SYMS)
        n = {2: rng.randint(2, 3), 3: rng.randint(3, 4), 4: rng.randint(5, 8)}[lv]
        return "".join(rng.choice(string.ascii_lowercase) for _ in range(n))

    def near(a):
        if kind in ("num", "str", "word") and len(a) >= 2:
            i = rng.randrange(len(a))
            pool = string.digits if kind == "num" else string.ascii_lowercase
            return a[:i] + rng.choice(pool) + a[i + 1:]
        if kind == "letter":
            return a.swapcase()
        return draw()

    a = draw()
    if same is None:
        same = rng.random() < 0.5
    if same:
        b, ans = a, "SAME"
    else:
        b = near(a) if (lv >= 2 and rng.random() < 0.5) else draw()
        while b == a:
            b = draw()
        ans = "DIFFERENT"
    return f"{a} compared with {b}", ans


# ---------- 2. matching ----------
def gen_mt(rng, lv):
    n = {1: rng.randint(2, 3), 2: rng.randint(3, 4), 3: rng.randint(4, 5), 4: rng.randint(6, 7)}[lv]
    if lv <= 2:
        start = rng.randint(0, 26 - n) if lv == 2 else 0
        keys = list(string.ascii_uppercase[start:start + n])
    elif rng.random() < 0.5:
        keys = rng.sample(string.ascii_uppercase, n)
    else:
        keys = [str(x) for x in rng.sample(range(1, 10), n)]
    vals = rng.sample(rng.choice([COLORS, ANIMALS, FRUITS, WORDS]), n)
    pairs = ", ".join(f"{k} = {v}" for k, v in zip(keys, vals))
    i = rng.randrange(n)
    if lv >= 2 and rng.random() < 0.4:
        return f"{pairs}. What matches {vals[i]}?", keys[i]
    return f"{pairs}. What matches {keys[i]}?", vals[i]


# ---------- 3. position ----------
def gen_ps(rng, lv):
    n = {1: 3, 2: 4, 3: 5, 4: rng.randint(6, 8)}[lv]
    kind = rng.choice(["num", "letter", "word"])
    if kind == "num":
        seq = [str(x) for x in rng.sample(range(0, 100), n)]
    elif kind == "letter":
        seq = rng.sample(string.ascii_lowercase, n)
    else:
        seq = rng.sample(WORDS, n)
    s = ", ".join(seq)
    r = rng.random()
    if lv >= 2 and r < 0.2:
        i = rng.randrange(n)
        return f"Which position is {seq[i]} in {s}?", ORD[i]
    if r < 0.4:
        return f"What is last in {s}?", seq[-1]
    i = rng.randrange(n)
    return f"What is {ORD[i]} in {s}?", seq[i]


# ---------- 4. ordering ----------
def gen_or(rng, lv):
    n = {1: 3, 2: 4, 3: 5, 4: rng.randint(6, 8)}[lv]
    if rng.random() < 0.7:
        hi = {1: 9, 2: 99, 3: 999, 4: 999}[lv]
        xs = rng.sample(range(0, hi + 1), n)
        asc = rng.random() < 0.65
        out = sorted(xs, reverse=not asc)
        d = "smallest to largest" if asc else "largest to smallest"
        return f"Arrange {', '.join(map(str, xs))} from {d}.", ", ".join(map(str, out))
    xs = rng.sample(string.ascii_lowercase, n)
    asc = rng.random() < 0.7
    out = sorted(xs, reverse=not asc)
    d = "alphabetical order" if asc else "reverse alphabetical order"
    return f"Arrange {', '.join(xs)} in {d}.", ", ".join(out)


# ---------- 5. quantity ----------
def gen_qt(rng, lv):
    if lv == 1:
        n = rng.randint(1, 5)
        return "How many items: " + " ".join([rng.choice(SYMS)] * n) + "?", str(n)
    if lv == 2:
        n = rng.randint(1, 9)
        if rng.random() < 0.5:
            items = [rng.choice(SYMS)] * n
        else:
            items = [rng.choice(SYMS) for _ in range(n)]
        return "How many items: " + " ".join(items) + "?", str(n)
    lo, hi = (4, 10) if lv == 3 else (10, 15)
    n = rng.randint(lo, hi)
    pool = rng.sample(SYMS, rng.randint(2, 3))
    items = [rng.choice(pool) for _ in range(n)]
    if rng.random() < 0.3:
        return "How many items: " + " ".join(items) + "?", str(n)
    t = rng.choice(pool)
    return f"How many {t} in: " + " ".join(items) + "?", str(items.count(t))


# ---------- 6. relationships ----------
def gen_rl(rng, lv):
    n = {1: 3, 2: 4, 3: 5, 4: rng.randint(6, 7)}[lv]
    ents = rng.sample(NAMES if (lv >= 3 and rng.random() < 0.5) else list(string.ascii_uppercase), n)  # ents[0] is greatest
    pos, neg, sp, sn = rng.choice(REL)
    stm = []
    for i in range(n - 1):
        a, b = ents[i], ents[i + 1]
        stm.append(f"{b} is {neg} than {a}." if (lv >= 2 and rng.random() < 0.4) else f"{a} is {pos} than {b}.")
    if lv >= 2:
        rng.shuffle(stm)
    if lv == 1 and n == 3 and rng.random() < 0.15:
        q, ans = "Which is in the middle?", ents[1]
    elif rng.random() < 0.55:
        q, ans = f"Which is {sp}?", ents[0]
    else:
        q, ans = f"Which is {sn}?", ents[-1]
    return " ".join(stm) + " " + q, ans


STAGES = [("same_different", "SD", gen_sd), ("matching", "MT", gen_mt), ("position", "PS", gen_ps),
          ("ordering", "OR", gen_or), ("quantity", "QT", gen_qt), ("relationships", "RL", gen_rl)]


def sha(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def make(stage, code, split, n, level, prompt, answer):
    text = f"Question: {prompt}\nAnswer: {answer}"
    return {"id": f"{code}-{split}-{n:05d}", "kind": "reasoning_drill", "stage": stage, "stage_code": code,
            "level": level, "split": split, "language": "en", "prompt": prompt, "answer": answer, "text": text,
            "provenance": "programmatic_generator_mentra_reasoning_primitives_v0.1",
            "license_status": "original_programmatic_owner_review", "source_sha256": sha(text)}


def unique(gen, rng, levels, need, seen, max_tries=400000):
    out, tries = [], 0
    while len(out) < need and tries < max_tries:
        tries += 1
        lv = rng.choice(levels)
        # same_different is forced to alternate SAME/DIFFERENT so answers stay 50/50
        p, a = gen(rng, lv, same=(len(out) % 2 == 0)) if gen is gen_sd else gen(rng, lv)
        if p in seen:
            continue
        seen.add(p)
        out.append((lv, p, a))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="..")
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--train", type=int, default=4000)
    ap.add_argument("--dev", type=int, default=400)
    ap.add_argument("--test", type=int, default=400)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    seen, files = set(), {"train": [], "dev": [], "test_length": []}
    short = {}
    for stage, code, gen in STAGES:
        # test_length: longer / larger than anything in train (level 4 only)
        t = unique(gen, rng, [4], a.test, seen)
        pool = unique(gen, rng, [1, 2, 3], a.train + a.dev, seen)
        # stratified split by level so dev matches train difficulty mix
        rng.shuffle(pool)
        frac = a.dev / (a.train + a.dev)
        dev, tr = [], []
        for lv in (1, 2, 3):
            g = [x for x in pool if x[0] == lv]
            k = round(len(g) * frac)
            dev += g[:k]
            tr += g[k:]
        rng.shuffle(dev), rng.shuffle(tr)
        for split, rows in (("train", tr), ("dev", dev), ("test_length", t)):
            for i, (lv, p, ans) in enumerate(rows):
                files[split].append(make(stage, code, split, i, lv, p, ans))
            short[(stage, split)] = len(rows)
    for split, rows in files.items():
        rng.shuffle(rows)
        with open(os.path.join(a.out, split, "reasoning_drills.jsonl"), "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print({f"{k[0]}/{k[1]}": v for k, v in short.items()})


if __name__ == "__main__":
    main()
