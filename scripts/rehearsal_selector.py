"""Uncertainty-guided rehearsal selection: anchor skills with few examples.

Catastrophic forgetting in a small tied-embedding transformer is drift in a
shared basin, not destructive interference. Rehearsal keeps old skills anchored,
but replaying thousands of rows per skill is the real CPU bottleneck. This
selector keeps only the examples the student is least certain about - the ones
closest to being forgotten - plus a diversity sample, per skill family.

Read-only: scores records, writes a selected JSONL. No training, no ledger.
Usage: python scripts/rehearsal_selector.py --records <jsonl> --out anchors.jsonl
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch

from mentra.artifacts.language import load, restore_model, tokenizer_from_state
from mentra.curriculum.planner import accepted


def score_record(model, tok, record: dict) -> float:
    """Mean log-probability of the expected answer; lower = more uncertain."""
    lines = record["text"].splitlines()
    if len(lines) < 2:
        return 0.0
    prompt = "\n".join(lines[:-1]) + "\n"
    expected = lines[-1].strip()
    prompt_ids = [1, *tok.encode(prompt)]
    answer_ids = tok.encode(expected)
    if not answer_ids:
        return 0.0
    ids = prompt_ids + answer_ids
    if len(ids) > model.cfg.context_size:
        ids = ids[-model.cfg.context_size:]
    with torch.no_grad():
        logits = model(torch.tensor([ids]))[0][0]
        # positions predicting each answer token
        start = len(ids) - len(answer_ids) - 1
        if start < 0:
            return 0.0
        total = 0.0
        for j, tid in enumerate(answer_ids):
            pos = start + j
            if pos < 0 or pos >= logits.shape[0]:
                continue
            lp = torch.log_softmax(logits[pos].double(), dim=-1)[tid].item()
            total += lp
    return total / len(answer_ids)


def family_of(record: dict) -> str:
    prov = str(record.get("provenance", ""))
    ident = str(record.get("id", ""))
    if "abstain" in prov or ident.startswith(("ra-", "rac-", "uac-", "dab", "uae")):
        return "abstention"
    if "verify" in prov or ident.startswith(("nc-", "nm-", "ncr-", "fcr-", "rv-", "rvt")):
        return "verification"
    if "role" in prov or ident.startswith(("roles-", "rg-", "rac-", "pt-", "fct-", "fce")):
        return "roles"
    return prov.split("|")[0][:24] or "other"


def select(records: list[dict], model, tok, per_family: int, uncertain_frac: float,
           seed: int) -> tuple[list[dict], dict]:
    rng = random.Random(seed)
    by_family: dict[str, list[tuple[float, dict]]] = {}
    for rec in records:
        s = score_record(model, tok, rec)
        by_family.setdefault(family_of(rec), []).append((s, rec))

    chosen: list[dict] = []
    stats: dict[str, dict] = {}
    for fam, items in sorted(by_family.items()):
        items.sort(key=lambda x: x[0])  # most uncertain (lowest logprob) first
        n_unc = max(1, int(per_family * uncertain_frac))
        n_rand = max(0, per_family - n_unc)
        picked = [rec for _, rec in items[:n_unc]]
        rest = items[n_unc:]
        rng.shuffle(rest)
        picked += [rec for _, rec in rest[:n_rand]]
        chosen.extend(picked)
        stats[fam] = {
            "pool": len(items),
            "selected": len(picked),
            "mean_logprob_pool": round(sum(s for s, _ in items) / len(items), 3),
            "mean_logprob_selected": round(sum(s for s, _ in items[:n_unc]) / max(1, n_unc), 3),
        }
    return chosen, stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", required=True, help="JSONL of candidate rehearsal records")
    ap.add_argument("--out", required=True)
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--per-family", type=int, default=40)
    ap.add_argument("--uncertain-frac", type=float, default=0.7)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    a = accepted(Path("output/academy/ledger"))
    cp = Path(args.checkpoint) if args.checkpoint else Path(a["checkpoint"])
    st = load(cp)
    model, tok = restore_model(st), tokenizer_from_state(st)
    model.eval()

    records = [json.loads(line) for line in Path(args.records).read_text(encoding="utf-8").splitlines() if line.strip()]
    chosen, stats = select(records, model, tok, args.per_family, args.uncertain_frac, args.seed)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(json.dumps(r) for r in chosen) + "\n", encoding="utf-8")
    print(json.dumps({
        "checkpoint": str(cp), "input_records": len(records), "selected": len(chosen),
        "per_family": args.per_family, "uncertain_frac": args.uncertain_frac,
        "families": stats,
    }, indent=2))


if __name__ == "__main__":
    main()
