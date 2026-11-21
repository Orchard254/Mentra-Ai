"""Full-skill diagnostic for any checkpoint: catches silent regressions.

Read-only. Runs the complete accepted-skill battery, including skills that
past lessons quietly dropped (patient role, two-fact verification, abstention,
capital/plural and unseen-noun role selection). Reports one table so a narrow
exam can never hide a lost capability again.

Usage: python scripts/diagnose_checkpoint.py [--checkpoint PATH] [--compare]
"""
from __future__ import annotations

import argparse
import random
from pathlib import Path

from mentra.artifacts.language import load, restore_model, tokenizer_from_state
from mentra.curriculum.planner import accepted
from kicd_stage_qualified import exam

import negative_facts as nf
import role_generalization as rg
import semantic_roles as sr
from context_facts import FORMS, PURPOSES
from theme_composition import THEMES


def battery(model, tok, seed: int = 31337) -> dict[str, dict]:
    r = random.Random(seed)
    out: dict[str, dict] = {}

    def score(name: str, rows: list[dict], ntok: int) -> None:
        res = exam(model, tok, rows, max_new_tokens=ntok)
        out[name] = {"accuracy": res["exact_accuracy"], "n": res["n"]}

    # Roles - agent and patient on taught vocabulary (the dropped skill)
    pairs = [r.sample(sr.NOUNS, 2) for _ in range(60)]
    score("roles_agent", sr.role_rows(pairs, "development", agent_only=True), 40)

    def patient(pairs_):
        rows = []
        for a, b in pairs_:
            rows.append({"id": f"d-p-{len(rows):04d}", "text":
                         f"The {a} chased the {b}. Who did the {a} chase?\nThe {b}.",
                         "answer_prefix": ""})
        return rows
    score("roles_patient", patient(pairs), 40)

    # Known open gaps - measured, not hidden
    ext = []
    for _ in range(60):
        a, b = r.sample(rg.NOUNS, 2)
        ext.append((a, b, 0, 0))
    score("roles_unseen_noun", rg.role_gen_rows(ext, "development", "dun"), 40)
    cap = [(a.capitalize(), b, 1, r.randrange(3)) for a, b in
           [r.sample(sr.NOUNS, 2) for _ in range(60)]]
    score("roles_capital", rg.role_gen_rows(cap, "development", "dcp"), 40)

    # Two-fact verification (the second dropped skill)
    score("verify_twofact", nf.build_mirrored(make_twofact(r, 60), "development"), 20)

    # Abstention on familiar nouns
    abst = []
    for _ in range(60):
        a, b, z = r.sample(sr.NOUNS, 3)
        abst.append((a, b, z, 0, 0))
    score("abstain_familiar", rg.abstain_contrast_rows(abst, "development", "dab"), 40)
    return out


def make_twofact(r: random.Random, n: int) -> list[tuple]:
    vocab = sorted({w for ws in THEMES.values() for w in ws})
    items = []
    while len(items) < n:
        s1, s2 = r.sample(vocab, 2)
        p1, p2 = r.sample(PURPOSES, 2)
        f1, f2 = r.randrange(len(FORMS)), r.randrange(len(FORMS))
        if f1 == f2:
            continue
        items.append((s1, p1, f1, s2, p2, f2, r.choice((1, 2)),
                      "yes" if r.random() < 0.5 else "no"))
    return items


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--compare", action="store_true", help="also score the current accepted parent")
    ap.add_argument("--prior", action="store_true", help="measure the frequent-noun output prior")
    args = ap.parse_args()

    a = accepted(Path("output/academy/ledger"))
    cp = Path(args.checkpoint) if args.checkpoint else Path(a["checkpoint"])
    st = load(cp)
    model, tok = restore_model(st), tokenizer_from_state(st)
    print(f"checkpoint: {cp}")
    print(f"lesson: {st['lesson_id']}  weights: {st['weights_sha256'][:16]}\n")

    cur = battery(model, tok)
    prev = None
    if args.compare:
        pst = load(Path(a["checkpoint"]))
        if pst["weights_sha256"] == st["weights_sha256"]:
            print("(compare skipped: checkpoint is the accepted parent)\n")
        else:
            pm, pt = restore_model(pst), tokenizer_from_state(pst)
            prev = battery(pm, pt)

    print(f"{'skill':<22}{'accuracy':>10}{'n':>6}   {'vs accepted':>12}")
    print("-" * 54)
    for name, v in cur.items():
        delta = ""
        if prev:
            d = v["accuracy"] - prev[name]["accuracy"]
            delta = f"{d:+.3f}"
        flag = "  <-- REGRESSION" if prev and delta.startswith("-") else ""
        print(f"{name:<22}{v['accuracy']:>10.3f}{v['n']:>6}   {delta:>12}{flag}")

    if args.prior:
        measure_prior(model, tok)

    print("\nKnown open gaps (roles_unseen_noun, roles_capital) are measured, not gates.")
    print("A skill below its historical level after a lesson is a coverage regression.")


def measure_prior(model, tok) -> None:
    """What token actually wins the noun argmax for unseen-noun role questions?"""
    import torch
    frequent = {"baker", "dog", "teacher", "brother", "neighbour", "cousin", "girl", "boy"}
    rng = random.Random(11)
    top1_correct = top5_correct = frequent_wins = fragment_wins = 0
    n = 0
    with torch.no_grad():
        while n < 100:
            a1, b1 = rng.sample(rg.DEV_WORDS, 2)
            prompt = f"The {a1} chased the {b1}. Who chased the {b1}?\nThe "
            logits = model(torch.tensor([[1] + tok.encode(prompt)]))[0][0, -1]
            logits[[0, 1, 3]] = -torch.inf
            logits[tok.vocab_size:] = -torch.inf
            top5 = [tok.decode([int(i)]).strip() for i in logits.topk(5).indices]
            top1_correct += top5[0] == a1
            top5_correct += a1 in top5
            frequent_wins += top5[0] in frequent
            fragment_wins += len(top5[0]) == 1
            n += 1
    print(f"\nFrequent-noun output prior (unseen nouns, n={n}):")
    print(f"  correct in top-1:      {top1_correct/n:.3f}")
    print(f"  correct in top-5:      {top5_correct/n:.3f}")
    print(f"  frequent noun wins:     {frequent_wins/n:.3f}")
    print(f"  single-char wins:       {fragment_wins/n:.3f}")


if __name__ == "__main__":
    main()
