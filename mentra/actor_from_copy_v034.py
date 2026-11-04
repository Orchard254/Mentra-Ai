"""V0.34: can a previously learned copy pattern help learn actor extraction?

Research only. Matched new-task/replay schedules from official V0.3 and the
historical copy-trained V0.5. Both sources are unmodified. The prior copy
checkpoint is a research baseline, NOT a released or independently confirmed
curriculum improvement. Never examine fresh final unless all guards pass.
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
from .copy_curriculum import ALPHABET, make_splits as copy_splits
from .evaluate import evaluate_bytes
from .qa_data import QAExample, examples as old_qa
from .syntax_curriculum import batched_answers
from .teach import qa_batch
from .tokenizer import ByteTokenizer

VERSION = "mentra-v0.34-copy-prerequisite-actor-v1"
SOURCES = {
    "official_v03": ("checkpoints/mentra-v0.3.pt", "a9c834e4b8a7bbb593f51e086eb860b8f9dba5e5caa819732c05f0786062438f"),
    "copy_v05": ("checkpoints/mentra-v0.5-copy.pt", "536157727937b30a44841dd54c55d300f15441c702d4a3a55724a031ad0cc672"),
}
SEEDS = (3401, 3402)
DATA_SEED = 340034
STEPS = 600
CHECKS = (200, 400, 600)
BATCH = 16
LR = 0.00035
TRAIN_TEMPLATES = ("{actor} {action}.", "Today {actor} {action}.")
VAL_TEMPLATES = ("{actor} {action}.", "At home, {actor} {action}.")
FINAL_TEMPLATES = ("{actor} {action}.", "By the pond, {actor} {action}.")
ACTIONS = ("reads the book", "opens the window", "holds a cup", "checks the map")
# A single 4-byte unknown first word is the new pattern; actions already known.


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sha(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def words():
    # Do not retest V0.5's original copy-training / validation / final tokens.
    copy_seen = {e.text for section in copy_splits(202605).values() for e in section}
    from .span_curriculum import _unique_words
    from .syntax_curriculum import unique_lexicons
    old_span = set(_unique_words(606, 580))
    old_syntax = unique_lexicons(707)
    old_terms = {w for v in old_syntax.values() for role in ("actors", "actions") for w in v[role]}
    population = [a+b+c+d for a in ALPHABET for b in ALPHABET for c in ALPHABET for d in ALPHABET]
    population = [w for w in population if w not in copy_seen and w not in old_span and w not in old_terms]
    random.Random(DATA_SEED).shuffle(population)
    tr, val, final = population[:240], population[240:276], population[276:312]
    assert len(tr) == 240 and len(val) == len(final) == 36
    assert not (set(tr) & set(val) or set(tr) & set(final) or set(val) & set(final))
    return {"train": tuple(tr), "validation": tuple(val), "sealed_final": tuple(final)}


def make_rows(names, template):
    examples = []
    for idx, actor in enumerate(names):
        action = ACTIONS[(idx * 7 + 1) % len(ACTIONS)]
        sentence = template.format(actor=actor, action=action)
        prompt = sentence + "\nWho? "
        ex = QAExample(prompt, actor, "who", sentence)
        if len((prompt + actor + "\n").encode("utf-8")) > 65:
            raise ValueError("Exceeds 64-byte model context")
        examples.append(ex)
    return examples


def cases(part):
    templates = {"train": TRAIN_TEMPLATES, "validation": VAL_TEMPLATES, "sealed_final": FINAL_TEMPLATES}[part]
    return {name: make_rows(words()[part], name) for name in templates}


def schedule(seed):
    rng = random.Random(seed + DATA_SEED)
    lengths = {"new": 480, "old_who": 72, "old_action": 72, "old_copy": 1500, "language": 0}
    steps = []
    for step in range(STEPS):
        slot = step % 10
        task = "new" if slot < 6 else ["old_who", "old_action", "old_copy", "language"][slot-6]
        size = lengths[task]
        # Choose language starting offsets against actual replay text length.
        if task == "language":
            size = len(Path("data/language_v0.2/train.txt").read_bytes()) - 65
        assert size > 0
        steps.append({"task": task, "indices": [rng.randrange(size) for _ in range(BATCH)]})
    return steps


def integrity():
    v = words()
    assert (len(v["train"]), len(v["validation"]), len(v["sealed_final"])) == (240,36,36)
    assert all(len(w) == 4 and set(w) <= set(ALPHABET) for seq in v.values() for w in seq)
    assert not set(v["train"]) & set(v["validation"])
    assert not set(v["train"]) & set(v["sealed_final"])
    assert not set(v["validation"]) & set(v["sealed_final"])
    assert len(set(TRAIN_TEMPLATES + VAL_TEMPLATES[1:] + FINAL_TEMPLATES[1:])) == 4
    assert all(len(row.prompt+row.answer+"\n") <= 65 for key in v for form in
               ({"train":TRAIN_TEMPLATES,"validation":VAL_TEMPLATES,"sealed_final":FINAL_TEMPLATES}[key])
               for row in make_rows(v[key],form))
    assert len(cases("train")) == 2
    assert len(copy_splits(202605)["train"]) == 1500
    for seed in SEEDS:
        t = schedule(seed)
        assert len(t) == STEPS
        assert ({k:sum(v["task"]==k for v in t) for k in ("new","old_who","old_action","old_copy","language")}
                == {"new":360,"old_who":60,"old_action":60,"old_copy":60,"language":60})
    return True


def protocol():
    integrity()
    p = {
        "version":VERSION,"code_sha256":digest(__file__),
        "sources":{k:{"path":v[0],"sha256":v[1]} for k,v in SOURCES.items()},
        "seeds":list(SEEDS),"steps_per_run":STEPS,"checkpoints":list(CHECKS),
        "optimizer":"AdamW","learning_rate":LR,"batch_size":BATCH,"clip_norm":1.0,"cpu_threads":2,
        "train_names_sha256":sha(words()["train"]),
        "validation_names_sha256":sha(words()["validation"]),
        "sealed_final_names_sha256":sha(words()["sealed_final"]),
        "train_templates":list(TRAIN_TEMPLATES), "validation_templates":list(VAL_TEMPLATES),
        "sealed_final_templates":list(FINAL_TEMPLATES),
        "schedule_sha256":{str(s):sha(schedule(s)) for s in SEEDS},
        "language_train_sha256":digest("data/language_v0.2/train.txt"),
        "language_val_sha256":digest("data/language_v0.2/val.txt"),
        "retention":"12 old Who and 12 Action; 24 heldout copy strings; 16 windows older language loss",
        "selection_gate":{"min_validation_exact_per_36_each_format":29,
                          "old_who_min_of_12":11,"old_action_min_of_12":11,
                          "max_language_loss_increase":0.15,
                          "copy_v05_min_retained_of_24":21,
                          "both_optimizer_seeds_required":True},
        "final_gate":{"min_exact_per_36_each_format":29,"both_optimizer_seeds_required":True},
        "sealed_final_rule":"For a source, score only once after both optimizer seeds qualify; use first eligible step; never tune on opened final.",
        "interpretation":"This compares different historically trained source checkpoints, NOT a controlled causal effect of copying; results stay research-only.",
        "limit":"Four-character names restricted to nine-character alphabet; known action phrases; two correlated optimization seeds per source; historical QA/copy validation exposed.",
        "no_official_promotion":True,
    }
    p["protocol_sha256"] = sha(p)
    return p


def verify(p):
    integrity()
    if sha(p) != sha(protocol()):
        raise ValueError("Frozen code/dataset/schedule changed")
    if p["protocol_sha256"] != sha({k:v for k,v in p.items() if k!="protocol_sha256"}):
        raise ValueError("Protocol self hash invalid")
    for path,h in SOURCES.values():
        if digest(path) != h:
            raise ValueError("Source checkpoint SHA mismatch: " + path)


def score(model, examples, token):
    got = batched_answers(model, [r.prompt for r in examples], token, limit=24, batch_size=36)
    return {"correct":sum(int(x==e.answer) for x,e in zip(got,examples)),"total":len(examples)}


def score_forms(model, group, tok):
    return {fmt: score(model,rows,tok) for fmt,rows in group.items()}


def retention(model,tok,qa,copy_val,lang_val):
    return {
        "who":score(model,qa["val"]["who"],tok),
        "action":score(model,qa["val"]["action"],tok),
        "copy":score(model,copy_val,tok),
        "language":evaluate_bytes(model,lang_val,windows=16),
    }


def eligible(v, now, old, source):
    return (all(g["correct"]>=29 for g in v.values())
            and now["who"]["correct"]>=11 and now["action"]["correct"]>=11
            and now["language"]["loss"]<=old["language"]["loss"]+0.15
            and (source!="copy_v05" or now["copy"]["correct"]>=21))


def final_pass(v):
    return all(z["correct"]>=29 for z in v.values())


def run(p, output):
    output=Path(output)
    if output.exists():raise FileExistsError(output)
    verify(p)
    torch.set_num_threads(2)
    tok=ByteTokenizer()
    qa=old_qa(1327)
    copy_split=copy_splits(202605)
    tr=[x for rows in cases("train").values() for x in rows]
    val=cases("validation")
    # Never instantiate the sealed-final QA cases before all run arms selected.
    copy_val=copy_split["val"][:24]
    old_lang=torch.tensor(tok.encode(Path("data/language_v0.2/val.txt").read_text()),dtype=torch.long)
    train_lang=torch.tensor(tok.encode(Path("data/language_v0.2/train.txt").read_text()),dtype=torch.long)
    originals={name:load_model(path,"cpu") for name,(path,_) in SOURCES.items()}
    baselines={name:{"validation":score_forms(model,val,tok),
                    "retention":retention(model,tok,qa,copy_val,old_lang)} for name,model in originals.items()}
    results={}; selected={}
    for seed in SEEDS:
        rng=random.Random(seed+DATA_SEED)
        batches=[]
        for sp in schedule(seed):
            if sp["task"]=="language":
                ix=sp["indices"]
                x=torch.stack([train_lang[i:i+64] for i in ix])
                y=torch.stack([train_lang[i+1:i+65] for i in ix])
            else:
                pool=tr if sp["task"]=="new" else (qa["train"]["who"] if sp["task"]=="old_who" else
                                                     qa["train"]["action"] if sp["task"]=="old_action" else copy_split["train"])
                x,y=qa_batch([pool[i] for i in sp["indices"]],tok,"cpu")
            batches.append((x,y))
        results[str(seed)]={}
        for source,(path,h) in SOURCES.items():
            torch.manual_seed(seed);random.seed(seed)
            m=load_model(path,"cpu")
            optimizer=torch.optim.AdamW(m.parameters(),lr=LR)
            history=[]; candidate=None
            for step,(x,y) in enumerate(batches,1):
                m.train();_,loss=m(x,y)
                optimizer.zero_grad(set_to_none=True);loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(),1.0);optimizer.step()
                if step in CHECKS:
                    v=score_forms(m,val,tok)
                    old=retention(m,tok,qa,copy_val,old_lang)
                    passes=eligible(v,old,baselines[source]["retention"],source)
                    history.append({"step":step,"validation":v,"retention":old,
                                    "pass":passes,"last_training_loss":round(float(loss.item()),6)})
                    if passes and candidate is None:
                        candidate=(step,copy.deepcopy(m.state_dict()))
                    print("V0.34",source,seed,step,
                          "val",[z["correct"] for z in v.values()],
                          "old",[old[k]["correct"] for k in ("who","action","copy")],
                          "pass",passes,flush=True)
            results[str(seed)][source]=history
            if candidate is not None: selected[(seed,source)]=candidate
    final={}
    for source in SOURCES:
        if all((s,source) in selected for s in SEEDS):
            # All selections fixed before this one-time, source-specific final.
            f=cases("sealed_final")
            final[source]={}
            for seed in SEEDS:
                step,state=selected[(seed,source)]
                chosen=load_model(SOURCES[source][0],"cpu")
                chosen.load_state_dict(state)
                final[source][str(seed)]={"selected_step":step,"formats":score_forms(chosen,f,tok)}
    report={"version":VERSION,"protocol_sha256":p["protocol_sha256"],
            "source_sha256":{k:v[1] for k,v in SOURCES.items()},"baselines":baselines,
            "results":results,"independent_final_scored_for_sources":list(final),
            "independent_final":final,
            "qualified_sources":[name for name in SOURCES if name in final and all(
                final_pass(z["formats"]) for z in final[name].values())],
            "new_weights_saved":False,"official_release_unchanged":True}
    if any(digest(path)!=h for path,h in SOURCES.values()):
        raise RuntimeError("Source changed during run")
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(report,indent=2)+"\n")
    return report


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    g=ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--freeze",type=Path)
    g.add_argument("--protocol",type=Path)
    g.add_argument("--validate",action="store_true")
    ap.add_argument("--output",type=Path,default=Path("benchmarks/v0.34_results.json"))
    args=ap.parse_args()
    if args.validate:
        assert integrity()
        p=protocol()
        assert p==json.loads(json.dumps(p))
        assert len(words()["train"])==240
        assert not eligible({"a":{"correct":30}},
                            {"who":{"correct":10},"action":{"correct":12},"copy":{"correct":24},"language":{"loss":0.1}},
                            {"language":{"loss":0.1}},"official_v03")
        assert not final_pass({"a":{"correct":28}})
        print("V0.34 integrity checks passed")
    elif args.freeze:
        if args.freeze.exists():raise FileExistsError(args.freeze)
        args.freeze.parent.mkdir(parents=True,exist_ok=True)
        args.freeze.write_text(json.dumps(protocol(),indent=2)+"\n")
        print("FROZEN",protocol()["protocol_sha256"])
    else:
        run(json.loads(args.protocol.read_text()),args.output)

if __name__=="__main__":
    main()
