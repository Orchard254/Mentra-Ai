"""V0.33 P01-b: prospective actor extraction over unfamiliar names and prefixes.

CPU-only research. Neither pretrained official checkpoint nor release weights change.
Only the first active-clause participant pattern is taught. The names and
prefixes in validation/final are disjoint from those taught in this lesson.

Usage:
  python -m mentra.actor_transfer_v033 --validate
  python -m mentra.actor_transfer_v033 --freeze benchmarks/v0.33_protocol.json
  python -m mentra.actor_transfer_v033 --protocol benchmarks/v0.33_protocol.json --output benchmarks/v0.33_results.json
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
from pathlib import Path

import torch

from .actor_invariance_v032 import SOURCE, SOURCE_SHA, digest, score
from .compositional_curriculum import load_model
from .evaluate import evaluate_bytes
from .language_data import ACTORS, ACTIONS
from .qa_data import QAExample, examples as historical_qa
from .teach import qa_batch
from .tokenizer import ByteTokenizer
from .train import sample_batch

VERSION = "mentra-v0.33-prospective-actor-lexical-transfer-v1"
TRAIN_NAMES = ("Luma", "Teko", "Ravi", "Seka", "Mino", "Pavo",
               "Deka", "Vano", "Beri", "Nika", "Felo", "Sumi")
VAL_NAMES = ("Kibo", "Zami", "Rela", "Toma")
FINAL_NAMES = ("Havi", "Noru", "Veki", "Dilo")
TRAIN_PREFIX = ("Near the gate, ", "In the yard, ", "By the road, ", "At the farm, ")
VAL_PREFIX = ("By the river, ", "At the hall, ")
FINAL_PREFIX = ("At the shop, ", "In the field, ")
SEEDS = (3301, 3302)
STEPS, CHECKS, BATCH, LR = 240, (80, 160, 240), 16, 0.00015


def sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def parts():
    known = [(actor, action) for actor in ACTORS for action in ACTIONS]
    random.Random(330033).shuffle(known)
    # Within-lesson pair split only. These known words were seen in original pretraining.
    return {"train": tuple(known[:64]), "validation": tuple(known[64:80]),
            "final": tuple(known[80:])}


def novel_pairs(names):
    # Three distinct action strings per name; all actions existed in V0.3.
    return tuple((name, ACTIONS[(i * 3 + j + 1) % len(ACTIONS)])
                 for i, name in enumerate(names) for j in range(3))


def make_rows(pairs, prefix):
    out = []
    for actor, action in pairs:
        written = actor.lower() if actor in ACTORS else actor
        sentence = prefix + written + " " + action + "."
        prompt = sentence + "\nWho? "
        ex = QAExample(prompt, actor, "who", sentence)
        if len((prompt + actor + "\n").encode()) > 65:
            raise ValueError(f"Exceeded 64 byte context: {len((prompt + actor).encode())} {sentence!r}")
        out.append(ex)
    return out


def groups(kind):
    n = {"train": TRAIN_NAMES, "validation": VAL_NAMES, "final": FINAL_NAMES}[kind]
    known = parts()[kind]
    prefixes = {"train": TRAIN_PREFIX, "validation": VAL_PREFIX, "final": FINAL_PREFIX}[kind]
    return {p.strip(): {"known": make_rows(known, p),
                         "unfamiliar_name": make_rows(novel_pairs(n), p)}
            for p in prefixes}


def schedule(seed):
    rng = random.Random(330033 + seed)
    nnew = (64 + 36) * len(TRAIN_PREFIX)
    result = []
    for step in range(STEPS):
        slot = step % 10
        task = "new" if slot < 6 else "old_action" if slot < 8 else "old_who" if slot < 9 else "language"
        length = {"new": nnew, "old_action":72, "old_who":72, "language":0}[task]
        result.append({"task":task, "indices": [rng.randrange(length) for _ in range(BATCH)] if length else []})
    return result


def integrity():
    assert len(set(TRAIN_NAMES+VAL_NAMES+FINAL_NAMES)) == 20
    assert all(n not in " ".join(ACTORS).lower() for n in TRAIN_NAMES+VAL_NAMES+FINAL_NAMES)
    assert len(set(TRAIN_PREFIX+VAL_PREFIX+FINAL_PREFIX)) == 8
    assert len({*parts()["train"], *parts()["validation"], *parts()["final"]}) == 96
    assert len(parts()["train"]) == 64 and len(parts()["validation"]) == len(parts()["final"]) == 16
    assert all(len(rows["known"]) == 16 and len(rows["unfamiliar_name"]) == 12
               for s in ("validation", "final") for rows in groups(s).values())
    assert all(len(rows["known"]) == 64 and len(rows["unfamiliar_name"]) == 36
               for rows in groups("train").values())
    for s in SEEDS:
        sch = schedule(s)
        assert len(sch) == STEPS
        assert {t:sum(x["task"]==t for x in sch) for t in ("new", "old_action", "old_who", "language")} == {
            "new":144,"old_action":48,"old_who":24,"language":24}
    # No exact sentence can be shared by training and evaluation, even for known words.
    def sentences(which):
        return {r.sentence for rows in groups(which).values() for g in rows.values() for r in g}
    assert not sentences("train") & sentences("validation")
    assert not sentences("train") & sentences("final")
    assert not sentences("validation") & sentences("final")
    assert len(historical_qa(1327)["train"]["who"]) == 72
    return True


def protocol():
    integrity()
    p = {
        "version": VERSION, "source":SOURCE, "source_sha256":SOURCE_SHA,
        "code_sha256":digest(__file__), "seeds":list(SEEDS),
        "training_steps_per_seed":STEPS, "checks":list(CHECKS),
        "batch_size":BATCH, "lr":LR,"optimizer":"AdamW", "cpu_threads":2,
        "gradient_clip":1.0,
        "split_pairs_sha256":sha(parts()),
        "names":{"train":list(TRAIN_NAMES),"validation":list(VAL_NAMES),"final":list(FINAL_NAMES)},
        "prefixes":{"train":list(TRAIN_PREFIX),"validation":list(VAL_PREFIX),"final":list(FINAL_PREFIX)},
        "schedule_sha256":{str(s):sha(schedule(s)) for s in SEEDS},
        "retention_baseline":"Official source V0.3 QA validation Who?/Action? and V0.2 language loss",
        "validation_gate":{
            "per_prefix_known_min_correct_of_16":15,
            "per_prefix_unfamiliar_min_correct_of_12":10,
            "old_who_min_of_12":11,"old_action_min_of_12":11,
            "language_max_loss_increase":0.15,
            "all_seeds_required":True,
        },
        "independent_final_gate":{
            "per_prefix_known_min_correct_of_16":15,
            "per_prefix_unfamiliar_min_correct_of_12":10,
            "all_seeds_required":True,
        },
        "selection":"First qualifying checkpoint (80,160,240); score final one time only if all seeds qualify.",
        "no_final_if_validation_fails":True,"no_weights_saved":True,"no_promotion":True,
        "limits":[
            "This tests actor extraction only in simple active syntax with an introductory phrase.",
            "All action strings were part of official V0.3 corpus; actor names are synthetic four-letter strings.",
            "Across-seed replication shares same official pretrained initialization.",
            "Historical old Who/Action retention sets are exposed and insufficient for broad release claims.",
            "After any final read those prompts are exposed and must not be used for further model selection.",
        ],
    }
    p["protocol_sha256"] = sha(p)
    return p


def verify(p):
    if digest(SOURCE)!=SOURCE_SHA: raise ValueError("Official checkpoint source hash mismatch")
    if sha(p)!=sha(protocol()): raise ValueError("Code, schedules, or protocol changed")
    if p["protocol_sha256"] != sha({k:v for k,v in p.items() if k!="protocol_sha256"}):
        raise ValueError("Bad protocol self hash")


def score_groups(model, token, examples):
    return {prefix:{name:score(model, cases, token) for name,cases in case_groups.items()}
            for prefix,case_groups in examples.items()}


def old_scores(model, token, hist, lang_val):
    return {"who":score(model,hist["val"]["who"],token),
            "action":score(model,hist["val"]["action"],token),
            "language":evaluate_bytes(model,lang_val,windows=16)}


def val_gate(scores, retention, baseline):
    return (all(g["known"]["correct"]>=15 and g["unfamiliar_name"]["correct"]>=10 for g in scores.values())
            and retention["who"]["correct"]>=11 and retention["action"]["correct"]>=11
            and retention["language"]["loss"] <= baseline["language"]["loss"] + .15)


def final_gate(scores):
    return all(g["known"]["correct"]>=15 and g["unfamiliar_name"]["correct"]>=10
               for g in scores.values())


def run(p, output):
    output=Path(output)
    if output.exists():raise FileExistsError("Refuse overwrite")
    verify(p)
    torch.set_num_threads(2)
    token=ByteTokenizer()
    hist=historical_qa(1327)
    train=[row for g in groups("train").values() for rows in g.values() for row in rows]
    val=groups("validation")
    lang_train=torch.tensor(token.encode(Path("data/language_v0.2/train.txt").read_text()),dtype=torch.long)
    lang_val=torch.tensor(token.encode(Path("data/language_v0.2/val.txt").read_text()),dtype=torch.long)
    source=load_model(SOURCE,"cpu")
    initial={"validation":score_groups(source,token,val),
             "old":old_scores(source,token,hist,lang_val)}
    out={};selected_states={}
    for seed in SEEDS:
        torch.manual_seed(seed);random.seed(seed)
        model=load_model(SOURCE,"cpu")
        opt=torch.optim.AdamW(model.parameters(),lr=LR)
        history=[]
        for step,item in enumerate(schedule(seed),1):
            if item["task"]=="language":
                x,y=sample_batch(lang_train,BATCH,64,"cpu")
            else:
                pool=train if item["task"]=="new" else hist["train"]["action" if item["task"]=="old_action" else "who"]
                x,y=qa_batch([pool[i] for i in item["indices"]],token,"cpu")
            model.train();_,loss=model(x,y)
            opt.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.0);opt.step()
            if step in CHECKS:
                scores=score_groups(model,token,val)
                old=old_scores(model,token,hist,lang_val)
                ok=val_gate(scores,old,initial["old"])
                history.append({"step":step,"validation":scores,"retention":old,
                                "passed":ok,"train_loss":round(float(loss.item()),6)})
                if ok and str(seed) not in selected_states:
                    selected_states[str(seed)]=(step,copy.deepcopy(model.state_dict()))
                print("v033",seed,step,[(k,v["known"]["correct"],v["unfamiliar_name"]["correct"]) for k,v in scores.items()],"retained",old["action"]["correct"],"gate",ok,flush=True)
        out[str(seed)]=history
    all_passed=all(str(s) in selected_states for s in SEEDS)
    sealed_final=None
    if all_passed:
        sealed_final={}
        final=groups("final")
        for s in SEEDS:
            step,state=selected_states[str(s)]
            model=load_model(SOURCE,"cpu")
            model.load_state_dict(state)
            scores=score_groups(model,token,final)
            sealed_final[str(s)]={"selected_step":step,"results":scores,"pass":final_gate(scores)}
    if digest(SOURCE)!=SOURCE_SHA:raise RuntimeError("Source checkpoint changed during training")
    result={"version":VERSION,"protocol_sha256":p["protocol_sha256"],"source_sha256":SOURCE_SHA,
            "initial":initial,"seeds":out,"validation_all_seeds_qualified":all_passed,
            "independent_final_scored":all_passed,"independent_final":sealed_final,
            "full_gate_passed":all_passed and all(x["pass"] for x in sealed_final.values()) if sealed_final else False,
            "no_weights_saved":True,"no_promotion":True}
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(result,indent=2)+"\n")
    return result


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    g=ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--validate",action="store_true")
    g.add_argument("--freeze",type=Path)
    g.add_argument("--protocol",type=Path)
    ap.add_argument("--output",type=Path,default=Path("benchmarks/v0.33_results.json"))
    args=ap.parse_args()
    if args.validate:
        integrity()
        assert not val_gate({"x":{"known":{"correct":16},"unfamiliar_name":{"correct":0}}},
                            {"who":{"correct":12},"action":{"correct":12},"language":{"loss":.3}},
                            {"language":{"loss":.3}})
        assert val_gate({"x":{"known":{"correct":16},"unfamiliar_name":{"correct":10}}},
                        {"who":{"correct":12},"action":{"correct":12},"language":{"loss":.3}},
                        {"language":{"loss":.3}})
        assert not final_gate({"x":{"known":{"correct":16},"unfamiliar_name":{"correct":9}}})
        assert final_gate({"x":{"known":{"correct":15},"unfamiliar_name":{"correct":10}}})
        print("V0.33 data, protocol and gate guards passed")
    elif args.freeze:
        if args.freeze.exists(): raise FileExistsError("Refuse overwrite")
        p=protocol();args.freeze.parent.mkdir(parents=True,exist_ok=True)
        args.freeze.write_text(json.dumps(p,indent=2)+"\n")
        print("FROZEN",p["protocol_sha256"])
    else:
        run(json.loads(args.protocol.read_text()),args.output)


if __name__=="__main__":main()
