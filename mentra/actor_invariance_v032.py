"""V0.32 P01-a: one-pattern actor-prefix invariance, from official V0.3.

Research-only, CPU, frozen fixed-budget update schedule. A pattern is NOT
certified just because training or exposed validation scores look good. This
study never trains patient, passive, negation, or question-generation skills.

Usage (from repository root, after restoring official checkpoint):
  python -m mentra.actor_invariance_v032 --freeze benchmarks/v0.32_protocol.json
  python -m mentra.actor_invariance_v032 --protocol benchmarks/v0.32_protocol.json \\
    --output benchmarks/v0.32_results.json
  python -m mentra.actor_invariance_v032 --validate
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
from pathlib import Path

import torch

from .compositional_curriculum import load_model
from .evaluate import evaluate_bytes
from .language_data import ACTORS, ACTIONS
from .qa_data import QAExample, examples as historical_qa
from .syntax_curriculum import batched_answers
from .teach import qa_batch
from .tokenizer import ByteTokenizer
from .train import sample_batch

VERSION = "mentra-v0.32b-official-actor-prefix-invariance-v1"
SOURCE = "checkpoints/mentra-v0.3.pt"
SOURCE_SHA = "a9c834e4b8a7bbb593f51e086eb860b8f9dba5e5caa819732c05f0786062438f"
SEEDS = (3201, 3202)
TRAIN_PREFIXES = ("Earlier, ", "Later, ", "Outside, ")
VAL_PREFIXES = ("At noon, ", "At dusk, ")
FINAL_PREFIXES = ("After rain, ", "Before noon, ")
STEPS = 240
CHECKS = (80, 160, 240)
BATCH = 16
LR = 0.00015


def sha(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def split_pairs():
    pairs = [(a, action) for a in ACTORS for action in ACTIONS]
    random.Random(320032).shuffle(pairs)
    out = {"train": tuple(pairs[:60]), "validation": tuple(pairs[60:78]),
           "sealed_final": tuple(pairs[78:])}
    assert len(set(out["train"]) | set(out["validation"]) | set(out["sealed_final"])) == 96
    assert not any(set(out[a]) & set(out[b]) for a, b in
                   (("train", "validation"), ("train", "sealed_final"),
                    ("validation", "sealed_final")))
    return out


def make_rows(part, prefixes):
    out = {}
    for prefix in prefixes:
        rows = []
        for actor, action in part:
            sentence = prefix + actor.lower() + " " + action + "."
            prompt = sentence + "\nWho? "
            row = QAExample(prompt, actor, "who", sentence)
            if len((prompt + actor + "\n").encode()) > 65:
                raise ValueError("Exceeded 64-byte context")
            rows.append(row)
        out[prefix.strip()] = rows
    return out


def training_schedule(seed):
    rng = random.Random(seed + 320032)
    # Six new-role batches, three old-Action batches and one language batch
    # in each block of ten updates. All indices and tasks are frozen.
    schedule = []
    for step in range(STEPS):
        slot = step % 10
        task = "actor" if slot < 6 else "old_action" if slot < 9 else "language"
        length = 60 * len(TRAIN_PREFIXES) if task == "actor" else 72 if task == "old_action" else 0
        samples = [rng.randrange(length) for _ in range(BATCH)] if length else []
        schedule.append({"task": task, "indices": samples})
    return schedule


def check_data():
    parts = split_pairs()
    assert tuple(map(len, parts.values())) == (60, 18, 18)
    assert len({*TRAIN_PREFIXES, *VAL_PREFIXES, *FINAL_PREFIXES}) == 7
    assert not ({"Now ", "At dawn "} & set(VAL_PREFIXES + FINAL_PREFIXES))
    assert len({x for a, _ in parts["train"] for x in (a,)}) == 8
    assert len({v for _, v in parts["train"]}) == 12
    for part, names in ((parts["train"], TRAIN_PREFIXES),
                        (parts["validation"], VAL_PREFIXES),
                        (parts["sealed_final"], FINAL_PREFIXES)):
        rows = make_rows(part, names)
        assert all(len(v) == len(part) for v in rows.values())
    qa = historical_qa(1327)
    assert len(qa["train"]["action"]) == 72
    assert len(qa["val"]["who"]) == len(qa["val"]["action"]) == 12
    assert all(sum(row["task"] == t for row in training_schedule(s)) == n
               for s in SEEDS for t,n in (("actor",144),("old_action",72),("language",24)))
    return True


def protocol():
    check_data()
    p = {
        "version": VERSION,
        "code_sha256": digest(__file__),
        "source": SOURCE,
        "source_sha256": SOURCE_SHA,
        "seeds": list(SEEDS),
        "steps": STEPS,
        "checkpoints": list(CHECKS),
        "batch_size": BATCH,
        "adamw_learning_rate": LR,
        "gradient_clip": 1.0,
        "cpu_threads": 2,
        "new_pattern": "P01-a: actor remains the first event participant after a leading adverbial clause",
        "prefix_train": TRAIN_PREFIXES,
        "prefix_validation": VAL_PREFIXES,
        "prefix_sealed_final": FINAL_PREFIXES,
        "pair_split_sha256": sha(split_pairs()),
        "schedule_sha256": {str(seed): sha(training_schedule(seed)) for seed in SEEDS},
        "retention": "Historical V0.3 QA validation Who?/Action? + V0.2 language validation loss",
        "gate": {
            "validation_each_prefix_min_accuracy": 0.9,
            "old_who_min_correct_of_12": 11,
            "old_action_min_correct_of_12": 11,
            "language_loss_max_increase": 0.15,
            "all_seeds_must_pass": True,
            "final_scored_only_after_all_seeds_pass": True,
        },
        "limits": [
            "Previously known 8 actor names and 12 action strings; no claim of new-word understanding.",
            "New pair splits are disjoint within this lesson, not from V0.3 pretraining.",
            "A leading-prefix pattern is not full agent/patient semantics or passive voice.",
            "Historical retention QA validation is exposed, not an independent test.",
            "Both optimizer seeds share one official source checkpoint.",
        ],
        "no_model_weights_saved": True,
        "no_promotion": True,
    }
    p["protocol_sha256"] = sha(p)
    return p


def verify(frozen):
    if digest(SOURCE) != SOURCE_SHA:
        raise ValueError("Official checkpoint hash mismatch")
    if sha(frozen) != sha(protocol()):
        raise ValueError("Frozen code, dataset, schedule, or protocol mismatch")
    if frozen["protocol_sha256"] != sha({k:v for k,v in frozen.items() if k != "protocol_sha256"}):
        raise ValueError("Bad self-hash")


def score(model, items, token):
    output = batched_answers(model, [r.prompt for r in items], token, limit=24, batch_size=32)
    n = sum(g == r.answer for g,r in zip(output,items))
    return {"correct": n, "total":len(items)}


def old_scores(model, token, history, lang_val):
    return {
        "who": score(model, history["val"]["who"], token),
        "action": score(model, history["val"]["action"], token),
        "language": evaluate_bytes(model, lang_val, windows=16),
    }


def pass_gate(v, old, old0):
    return (
        all(row["correct"] >= 0.90 * row["total"] for row in v.values())
        and old["who"]["correct"] >= 11
        and old["action"]["correct"] >= 11
        and old["language"]["loss"] <= old0["language"]["loss"] + 0.15
    )


def run(frozen, destination):
    dest = Path(destination)
    if dest.exists():
        raise FileExistsError("Refuse to overwrite measurement")
    verify(frozen)
    torch.set_num_threads(2)
    token = ByteTokenizer()
    parts = split_pairs()
    train = [r for rs in make_rows(parts["train"], TRAIN_PREFIXES).values() for r in rs]
    val = make_rows(parts["validation"], VAL_PREFIXES)
    hist = historical_qa(1327)
    old_train = hist["train"]["action"]
    lang_train = torch.tensor(token.encode(Path("data/language_v0.2/train.txt").read_text()), dtype=torch.long)
    lang_val = torch.tensor(token.encode(Path("data/language_v0.2/val.txt").read_text()), dtype=torch.long)
    source = load_model(SOURCE, "cpu")
    initial = {"validation": {k:score(source,items,token) for k,items in val.items()},
               "old":old_scores(source,token,hist,lang_val)}
    results = {}
    selected_states = {}
    for seed in SEEDS:
        torch.manual_seed(seed)
        random.seed(seed)
        m = load_model(SOURCE,"cpu")
        optim = torch.optim.AdamW(m.parameters(), lr=LR)
        history=[]
        selected = None
        for step, spec in enumerate(training_schedule(seed), 1):
            if spec["task"] == "language":
                x,y = sample_batch(lang_train,BATCH,64,"cpu")
            else:
                pool = train if spec["task"] == "actor" else old_train
                x,y = qa_batch([pool[i] for i in spec["indices"]],token,"cpu")
            m.train()
            _,loss=m(x,y)
            optim.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(),1.0)
            optim.step()
            if step in CHECKS:
                validation = {k:score(m,rows,token) for k,rows in val.items()}
                old = old_scores(m,token,hist,lang_val)
                ok=pass_gate(validation,old,initial["old"])
                history.append({"step":step,"validation":validation,"old":old,
                                "gate_pass":ok,"last_loss":round(loss.item(),6)})
                if ok and selected is None:
                    selected = (step, copy.deepcopy(m.state_dict()))
                print("v032",seed,step,{k:v["correct"] for k,v in validation.items()},
                      "old_action",old["action"]["correct"],"passed",ok,flush=True)
        results[str(seed)] = history
        if selected is not None:
            selected_states[str(seed)] = selected
    eligible = all(any(item["gate_pass"] for item in history) for history in results.values())
    # Do not touch final unless each independent optimizer seed passed all
    # validation and retention gates; even then results are exploratory.
    final = None
    if eligible:
        # One-time sealed final evaluation after every seed's selection is fixed.
        final_cases = make_rows(parts["sealed_final"], FINAL_PREFIXES)
        final = {}
        for seed in SEEDS:
            step, state = selected_states[str(seed)]
            chosen = load_model(SOURCE,"cpu")
            chosen.load_state_dict(state)
            final[str(seed)] = {"selected_step": step,
                                "formats": {k:score(chosen,rows,token)
                                            for k,rows in final_cases.items()}}
    if digest(SOURCE) != SOURCE_SHA:
        raise RuntimeError("Checkpoint changed during training")
    result = {"version":VERSION,"protocol_sha256":frozen["protocol_sha256"],
              "source_sha256":SOURCE_SHA,"initial":initial,"seeds":results,
              "all_seeds_passed":eligible,"sealed_final_scored":eligible,
              "sealed_final":final,
              "no_weights_saved":True,"no_promotion":True}
    dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_text(json.dumps(result, indent=2)+"\n")
    return result


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    group=ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--freeze",type=Path)
    group.add_argument("--protocol",type=Path)
    group.add_argument("--validate",action="store_true")
    ap.add_argument("--output",type=Path,default=Path("benchmarks/v0.32_results.json"))
    args=ap.parse_args()
    if args.validate:
        assert check_data()
        assert sha(json.loads(json.dumps(protocol()))) == sha(protocol())
        assert not pass_gate({x:{"correct":0,"total":18} for x in ("a","b")},
                             {"who":{"correct":12},"action":{"correct":12},
                              "language":{"loss":1.0}},
                             {"language":{"loss":1.0}})
        assert not pass_gate({x:{"correct":18,"total":18} for x in ("a","b")},
                             {"who":{"correct":12},"action":{"correct":10},
                              "language":{"loss":1.0}},
                             {"language":{"loss":1.0}})
        assert pass_gate({x:{"correct":18,"total":18} for x in ("a","b")},
                         {"who":{"correct":12},"action":{"correct":12},
                          "language":{"loss":1.0}},
                         {"language":{"loss":1.0}})
        print("V0.32 data/protocol guards passed")
    elif args.freeze:
        if args.freeze.exists():raise FileExistsError(args.freeze)
        args.freeze.parent.mkdir(parents=True,exist_ok=True)
        args.freeze.write_text(json.dumps(protocol(),indent=2)+"\n")
        print("FROZEN",protocol()["protocol_sha256"])
    else:
        run(json.loads(args.protocol.read_text()),args.output)


if __name__ == "__main__":
    main()
