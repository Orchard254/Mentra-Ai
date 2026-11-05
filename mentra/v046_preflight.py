"""V0.46 protocol preflight only. ZERO optimizer construction, steps, and training.
This module has no train mode. A later owner-authorized implementation must
preserve the frozen generation, split, masks, and V0.45 cycle3 criteria.
"""
from __future__ import annotations
import argparse
import collections
import hashlib
import inspect
import itertools
import json
import random
import subprocess
import time
from pathlib import Path

import torch
from .forward_transfer_v041 import ALPHABET, CFG, BATCH, GRID, LR, new_model
from .sequence_rules_v040 import splits, validate_splits
from .v042_runner import weight_digest, stream_prefix
from .v045_runner import environment

ROOT = Path(__file__).resolve().parent.parent
SPEC = ROOT / "benchmarks/v0.46_preregistered_thresholds.json"
REPAIRED = ROOT / "benchmarks/v0.40_heldout_symbol_sets_repaired.json"
BASE_SHA = "2589e0daace1f3ee848f9491516e1e35a1e4ec6dfa91b64854e5f5688a2ed1e5"
SPEC_BLOB = "30745331cb19ebde0a468353e1d148bc4a9281bb"
SPEC_COMMIT = "87173b7341f76dbfe82f039da81090976d7a582b"
A2_COMMIT = "83290a8818db9bcd82e0613c57dc5e832faff061"
A2_BLOB = "faf5e9621502a13b84bd8736a72fc4d7fd0f5f70"
SEEDS = range(4401,4411)
PERIODS = (2,4,5)
CANDIDATES = (2,3,4,5,6)
CAP = 60000
K = {2:17,4:124,5:198,6:231}

def sha(raw:bytes)->str:
    return hashlib.sha256(raw).hexdigest()

def git(*a):
    return subprocess.run(["git",*a],cwd=ROOT,capture_output=True,
                          text=True,check=True).stdout.strip()

def generate_period(symbols:str,total:int)->str:
    """Distinct-symbol period p; total includes the answer token."""
    p=len(symbols)
    assert p in CANDIDATES and len(set(symbols)) == p
    assert all(z in ALPHABET for z in symbols)
    assert 2*p+1 <= total <= 64
    return "".join(symbols[i%p] for i in range(total))

def score_mask(p:int,total:int)->list[int]:
    """Logit at i-1 predicts token i; use only i>p and prefix i>=2p."""
    assert p in CANDIDATES and 2*p+1 <= total <= 64
    return [int(i > p and i >= 2*p) for i in range(1,total)]

def compatible_predictions(prefix:str)->dict[int,str]:
    """All viable distinct-symbol periods among {2,3,4,5,6}."""
    found={}
    for p in CANDIDATES:
        if len(prefix) < 2*p: continue
        if len(set(prefix[:p])) != p: continue
        if all(c == prefix[i%p] for i,c in enumerate(prefix)):
            found[p]=prefix[len(prefix)%p]
    return found

def ambiguity_check(p:int,seq:str)->dict:
    prefix,answer=seq[:-1],seq[-1]
    cand=compatible_predictions(prefix)
    reasons=[]
    if len(prefix)<2*p: reasons.append("less_than_two_full_periods")
    if p not in cand: reasons.append("true_period_incompatible")
    if len(cand)!=1: reasons.append("period_ambiguous")
    if cand.get(p)!=answer: reasons.append("incorrect_next_symbol")
    if len(seq)>64: reasons.append("context_exceeded")
    return {"status":"KEPT" if not reasons else "DISCARDED",
            "reasons":reasons,"candidates":cand,"target":answer}

def sorted_by_hash(p:int):
    """Rank unordered sets without global RNG state or seed leakage."""
    allsets=["".join(c) for c in itertools.combinations(ALPHABET,p)]
    rank=lambda s:sha(("mentra-v046-split-v1|p=%s|%s"%(p,s)).encode())
    return sorted(allsets,key=lambda s:(rank(s),s))

def order_for_eval(p:int,word:str)->str:
    """One deterministic permutation for held-out p4/p5/p6 sets."""
    if p==2:
        return word
    rank=lambda t:sha(("mentra-v046-eval-v1|p=%s|%s"%(p,"".join(t))).encode())
    return "".join(min(itertools.permutations(word),key=lambda t:(rank(t),t)))

def make_splits():
    result={}
    for p in (2,4,5,6):
        ranked=sorted_by_hash(p)
        heldout=ranked[:K[p]]
        training=ranked[K[p]:]
        assert len(heldout)+len(training)==len(list(itertools.combinations(ALPHABET,p)))
        assert not (set(heldout)&set(training))
        assert set("".join(training))==set(ALPHABET)
        for s in heldout:
            assert all(any(c in x for x in training) for c in s)
        eval_ordered=(
            sorted("".join(t) for w in heldout for t in itertools.permutations(w))
            if p==2 else [order_for_eval(p,w) for w in heldout])
        assert len(eval_ordered)==(2*K[p] if p==2 else K[p])
        assert all("".join(sorted(w)) in heldout for w in eval_ordered)
        assert len(set(eval_ordered))==len(eval_ordered)
        result[p]={"heldout_unordered":heldout,"train_unordered":training,
                   "heldout_ordered_eval":eval_ordered}
    return result

def pick_train_tuple(rng:random.Random,group:list[str])->str:
    """Uniform training unordered set then uniform permutation for its period."""
    w=rng.choice(group)
    arr=list(w)
    rng.shuffle(arr)
    return "".join(arr)

def mixed_training_batch(seed:int,batch_index:int,sets):
    """Deterministic example/offset stream: 25 rows, one uniform p per batch.
    Batch-based period sampling implies uniform per-example period in expectation.
    """
    rng=random.Random(seed*4601+46)
    for _ in range(batch_index+1):
        p=rng.choice(PERIODS)
        total=rng.randint(2*p+1,24)
        keys=[pick_train_tuple(rng,sets[p]["train_unordered"]) for i in range(BATCH)]
        rows=[generate_period(w,total) for w in keys]
        offsets=[rng.randint(0,64-(total-1)) for i in range(BATCH)]
    return p,total,keys,rows,offsets,score_mask(p,total)

def random_control_rows(seed:int,batch_index:int,matching_batch):
    """IID random symbols, no rule. Match M period/length/offset/loss mask.
    This constructs batches only; no training or optimizer in this module.
    """
    p,total,_,_,offsets,mask=matching_batch
    rng=random.Random(seed*7817+57+batch_index)
    rows=["".join(rng.choice(ALPHABET) for i in range(total)) for _ in range(BATCH)]
    return {"p_for_mask_only":p,"total":total,"rows":rows,
            "offsets":offsets,"loss_mask":mask}

def durable_streak(points:list[bool],followups:int=10):
    """Return first acquiring grid *index*, or None; a failure resets streak."""
    streak=0
    for i,val in enumerate(points):
        streak=streak+1 if val else 0
        if streak==followups+1:
            return i-followups
    return None

def verify_frozen():
    assert git("merge-base","--is-ancestor",SPEC_COMMIT,"HEAD")==""
    assert git("merge-base","--is-ancestor",A2_COMMIT,"HEAD")==""
    assert git("rev-parse","HEAD:benchmarks/v0.46_amendment_a2_2026-11-05.md")==A2_BLOB
    print("A2_COMMITTED_BEFORE_TRAINING",A2_COMMIT,A2_BLOB,flush=True)
    assert git("rev-parse","HEAD:benchmarks/v0.46_preregistered_thresholds.json")==SPEC_BLOB
    assert git("rev-parse",SPEC_COMMIT+":benchmarks/v0.46_preregistered_thresholds.json")==SPEC_BLOB
    expected_git_bytes=git("show",SPEC_COMMIT+":benchmarks/v0.46_preregistered_thresholds.json").encode()+b"\n"
    assert SPEC.read_bytes()==expected_git_bytes,"CHANGED_PREREG_BYTES"
    assert sha(REPAIRED.read_bytes())==BASE_SHA
    spec=json.loads(SPEC.read_bytes())
    assert spec["version"]=="V0.46"
    assert spec["status"]=="PREREGISTERED_BEFORE_ANY_V046_OPTIMIZER_STEP"
    assert spec["seeds"]==list(SEEDS) and spec["arms"]==["A","M","N"]
    assert spec["cap_per_phase_examples"]==CAP and spec["grid_examples"]==GRID==250
    assert spec["batch_size"]==BATCH==25 and spec["learning_rate"]==LR==0.0005
    assert spec["architecture"]==str(CFG)
    assert spec["preflight_only"]["no_optimizer_instantiation_or_steps"]
    frozen=json.loads(REPAIRED.read_bytes())
    generated=splits()
    validate_splits(frozen)
    for k in ("train_repeat","heldout_repeat","train_cycle3","heldout_cycle3"):
        assert generated[k]==frozen[k],k
    print("PREREG_COMMITTED_SHA",SPEC_COMMIT,flush=True)
    print("THRESHOLDS_FILE_SHA256",sha(SPEC.read_bytes()),flush=True)
    print("SPLIT_V045_SHA256",sha(REPAIRED.read_bytes()),flush=True)
    return spec,frozen

def inspect_audit(sets):
    print("GENERATOR_CODE_BEGIN")
    for f in (generate_period,score_mask,compatible_predictions,ambiguity_check,
              sorted_by_hash,make_splits,mixed_training_batch,random_control_rows,
              a1_candidate_predictions,a1_audit_prefix,audit_a1_exhaustive):
        print(inspect.getsource(f))
    print("GENERATOR_CODE_END")
    for p in (2,4,5,6):
        x=sets[p]
        print("SPLIT_FULL_HOLDOUT_UNORDERED_PERIOD",p,json.dumps(x["heldout_unordered"]))
        print("SPLIT_FULL_TRAIN_UNORDERED_PERIOD",p,json.dumps(x["train_unordered"]))
        print("SPLIT_FULL_HELDOUT_ORDERED_EVAL_PERIOD",p,json.dumps(x["heldout_ordered_eval"]))
        print("SPLIT_COUNTS",p,"train",len(x["train_unordered"]),"holdout",len(x["heldout_unordered"]),
              "heldout_ordered_eval",len(x["heldout_ordered_eval"]))
    for p in PERIODS:
        counts=collections.Counter()
        samples={"KEPT":[],"DISCARDED":[]}
        # Full length audit for first 12 distinct training sets per period.
        for key in sets[p]["train_unordered"][:12]:
            w=order_for_eval(p,key)
            for total in range(5,25):
                if total<2*p+1:
                    v={"status":"DISCARDED","reasons":["less_than_two_full_periods"],"candidates":{}}
                    seq=w[:min(total,p)]
                else:
                    seq=generate_period(w,total)
                    v=ambiguity_check(p,seq)
                counts[v["status"]]+=1
                for reason in v["reasons"]: counts["reason_"+reason]+=1
                if len(samples[v["status"]])<3:
                    samples[v["status"]].append({"period":p,"total":total,
                                                 "example":seq,"audit":v})
        print("AMBIGUITY_AUDIT_COUNTS",p,json.dumps(dict(counts),sort_keys=True))
        for key in ("KEPT","DISCARDED"):
            print("AMBIGUITY_EXAMPLES",p,key,json.dumps(samples[key]))
        assert counts["KEPT"]==12*(24-2*p)
        assert counts["DISCARDED"]==12*(2*p-4)
        assert counts.get("reason_period_ambiguous",0)==0
        for total in (2*p+1,24):
            mask=score_mask(p,total)
            assert len(mask)==total-1 and sum(mask)==total-2*p
            assert all(not mask[i-1] for i in range(1,2*p))
            assert all(mask[i-1] for i in range(2*p,total))
            print("SCORING_MASK",p,total,"target_index_1based_start",2*p+1,
                  "mask_logits_positions",mask)
        for w in sets[p]["heldout_ordered_eval"][:2]:
            sample=generate_period(w,2*p+1)
            assert ambiguity_check(p,sample)["status"]=="KEPT"
            print("HELDOUT_SAMPLE",p,sample,ambiguity_check(p,sample))
    for p in (3,6):
        sample= "abc" if p==3 else "abcdef"
        s=generate_period(sample,2*p+1)
        print("ZERO_SHOT_AMBIGUITY_SAMPLE",p,s,ambiguity_check(p,s))
        assert ambiguity_check(p,s)["status"]=="KEPT"


def a1_candidate_predictions(prefix: str) -> dict[str, str]:
    """Enumerate complete AND not-yet-complete distinct-symbol candidate rules.

    The value is the SORTED SET of all possible next symbols, not a guessed
    single token. A partial p-period must have pairwise distinct prefix bytes;
    its next unseen base-period symbol can be any remaining alphabet byte.
    """
    out = {}
    n = len(prefix)
    for p in CANDIDATES:
        if n < p:
            if len(set(prefix)) == n:
                out[f"period_{p}"] = "".join(sorted(set(ALPHABET)-set(prefix)))
        elif len(set(prefix[:p])) == p and all(
            prefix[i] == prefix[i % p] for i in range(n)
        ):
            out[f"period_{p}"] = prefix[n % p]
    if len(set(prefix)) == n and n < len(ALPHABET):
        out["distinct-symbol"] = "".join(sorted(set(ALPHABET)-set(prefix)))
    return out


def a1_audit_prefix(prefix: str, true_next: str) -> dict:
    """Unique next byte under *all* prefix-consistent candidate rules."""
    choices = a1_candidate_predictions(prefix)
    union = set("".join(choices.values()))
    keep = bool(choices) and union == {true_next}
    return {
        "status": "KEPT" if keep else "DISCARDED",
        "prefix": prefix,
        "true_next": true_next,
        "candidates": choices,
        "all_possible_next": "".join(sorted(union)),
        "reason": "" if keep else ("NO_CANDIDATE" if not choices else
                                 "AMBIGUOUS_OR_INCORRECT_NEXT")
    }


def audit_a1_exhaustive(sets, legacy):
    """Full ordered-tuples x scored-prefix-index enumeration; no sampling.

    Audit M p2/4/5 every permutation of EVERY training and held-out set;
    legacy cycle3 p3 all 990 train/330 heldout ordered tuples;
    p6 heldout zero-shot diagnostic orderings. Exact one-period examples
    are printed separately as necessarily non-gating short-prefix probes.
    """
    print("A1_FULL_AUDIT_BEGIN", flush=True)
    print("A1_CANDIDATE_RULES", list(CANDIDATES)+["distinct-symbol"],flush=True)
    for p in (2,4,5,6):
        for total in range(2*p+1, 25):
            print("A1_MASK", "period",p,"total",total,
                  "target_index_zero_based_start",2*p,
                  "mask",score_mask(p,total))
    for total in range(6,25):
        print("A2_CYCLE3_MASK", "total",total,
              "target_index_zero_based_start",6,
              "mask",[int(i>=6) for i in range(1,total)])
    print("A2_UNSCORED_ONE_PERIOD_ABC",json.dumps(a1_audit_prefix("abc","a"),sort_keys=True),flush=True)
    print("A2_UNSCORED_SHORT_PREFIX_DIAGNOSTICS",[
       {"target_index":j,**a1_audit_prefix("abcabc"[:j],"abcabc"[j])} for j in (3,4,5)],flush=True)
    all_count=collections.Counter()
    bad_scored=[]
    for p in (2,4,5,3,6):
        for split in ("train","heldout"):
            if p==6 and split=="train":
                continue
            if p==3:
                words=legacy["train_cycle3" if split=="train" else "heldout_cycle3"]
                first_index=6
                last_index=23 if split=="train" else 63
            elif p==6:
                words=sets[p]["heldout_ordered_eval"]
                first_index=2*p
                last_index=23
            else:
                keys=sets[p]["train_unordered" if split=="train" else "heldout_unordered"]
                words=("".join(q) for w in keys for q in itertools.permutations(w))
                first_index=2*p
                last_index=23
            counts=collections.Counter()
            by_index=collections.defaultdict(collections.Counter)
            examples={"KEPT":[],"DISCARDED":[]}
            num_words=0
            for word in words:
                num_words += 1
                assert len(word)==p and len(set(word))==p
                # Deliberately include a prefix of exactly one period; it is
                # NOT scored unless the frozen loss mask says otherwise.
                if num_words==1:
                    prefix=generate_period(word,2*p+1)[:p]
                    print("A1_ONE_PERIOD_PREFIX",p,split,
                          json.dumps(a1_audit_prefix(prefix,word[0]),sort_keys=True))
                full=generate_period(word,last_index+1)
                for j in range(first_index,last_index+1):
                    result=a1_audit_prefix(full[:j],full[j])
                    status=result["status"]
                    counts[status]+=1
                    by_index[j][status]+=1
                    all_count[status]+=1
                    if len(examples[status])<3:
                        examples[status].append({"period":p,"split":split,
                                                  "target_index":j,**result})
                    if status=="DISCARDED" and len(bad_scored)<12:
                        bad_scored.append({"period":p,"split":split,
                                          "word":word,"target_index":j,**result})
            print("A1_AUDIT_COUNTS",p,split,"ordered_tuples",num_words,
                  "scored_prefixes",sum(counts.values()),
                  json.dumps(dict(counts),sort_keys=True),flush=True)
            print("A1_AUDIT_BY_INDEX",p,split,
                  json.dumps({str(j):dict(c) for j,c in sorted(by_index.items())},
                             sort_keys=True),flush=True)
            for status in ("KEPT","DISCARDED"):
                print("A1_AUDIT_EXAMPLES",p,split,status,
                      json.dumps(examples[status],sort_keys=True),flush=True)
    print("A1_GLOBAL_AUDIT_COUNTS",json.dumps(dict(all_count),sort_keys=True),flush=True)
    if all_count["DISCARDED"]:
        print("A1_HARD_GATE_FAIL_AMBIGUOUS_SCORED_PREFIXES",
              all_count["DISCARDED"],"FIRST_CASES",
              json.dumps(bad_scored,sort_keys=True),flush=True)
        raise AssertionError("A1_ABORT_AMBIGUOUS_SCORED_PREFIX_NO_TRAINING")
    print("A1_HARD_GATE_PASS_NO_AMBIGUOUS_SCORED_PREFIXES",flush=True)
    print("A2_HARD_GATE_PASS_ZERO_SCORED_DISCARDS",flush=True)


def verify_batch_and_model(sets,legacy):
    assert durable_streak([True]*10)==None
    assert durable_streak([True]*11)==0
    assert durable_streak([True]*3+[False]+[True]*11)==4
    assert durable_streak([False]*4+[True]*11)==4
    assert len(legacy["heldout_cycle3"])==330
    for seed in SEEDS:
        hashes=[weight_digest(new_model(seed)) for _ in ("A","M","N")]
        assert len(set(hashes))==1 and new_model(seed).parameter_count()==254592
        streams=[stream_prefix(seed,True,legacy["train_cycle3"]) for _ in ("A","M","N")]
        assert streams[0]==streams[1]==streams[2]
        print("INITIAL_MODEL_AND_CYCLE3_FIRST100_STREAMS_IDENTICAL",seed,
              hashes[0],streams[0][0],streams[0][1])
    for seed in (4401,4402,4403):
        matched=0
        distinct_N=set()
        first_examples=[]
        for index in range(200):
            b=mixed_training_batch(seed,index,sets)
            p,total,keys,rows,offsets,mask=b
            n=random_control_rows(seed,index,b)
            m_metadata=(p,total,tuple(offsets),tuple(mask))
            n_metadata=(n["p_for_mask_only"],n["total"],tuple(n["offsets"]),tuple(n["loss_mask"]))
            assert m_metadata==n_metadata
            assert len(n["rows"])==BATCH and all(len(x)==total and set(x)<=set(ALPHABET) for x in n["rows"])
            assert n["rows"]!=rows,("N_COPIED_PERIODIC_ROWS",seed,index)
            distinct_N.update("".join(n["rows"]))
            if index in (0,1,2,199):
                first_examples.append({"batch":index,"period":p,"total":total,"offsets":offsets,
                      "mask":mask,"M_first_row":rows[0],"N_first_row":n["rows"][0],
                      "M_N_metadata_identical":True})
            matched+=1
        assert matched==200 and distinct_N==set(ALPHABET)
        print("A2_N_MATCHED_200_BATCHES_ZERO_OPTIMIZER",seed,"matched",matched,
              "alphabet_seen","".join(sorted(distinct_N)), "examples",json.dumps(first_examples),flush=True)
    print("A2_N_DRY_CHECK_PASS",flush=True)
    for p in PERIODS:
        found=False
        for idx in range(30):
            batch=mixed_training_batch(4401,idx,sets)
            if batch[0]!=p:continue
            found=True
            actual,total,keys,rows,offsets,mask=batch
            assert actual==p and len(rows)==len(offsets)==len(keys)==BATCH
            assert all("".join(sorted(w)) in sets[p]["train_unordered"] for w in keys)
            assert all(ambiguity_check(p,seq)["status"]=="KEPT" for seq in rows)
            assert all(0<=x<=64-(total-1) for x in offsets)
            assert sum(mask)==total-2*p
            ctrl=random_control_rows(4401,idx,batch)
            assert len(ctrl["rows"])==BATCH and ctrl["loss_mask"]==mask
            assert ctrl["offsets"]==offsets and len(ctrl["rows"][0])==total
            # Read-only forward+shape validation; no gradients or optimizer.
            model=new_model(4401)
            from .constant_position_offset_pilot_v039 import forward_with_offsets
            x=torch.tensor([[ord(z) for z in seq[:-1]] for seq in rows],dtype=torch.long)
            with torch.inference_mode():
                logits,_=forward_with_offsets(model,x,torch.tensor(offsets))
            assert tuple(logits.shape)==(BATCH,total-1,256)
            print("DRY_FORWARD_NO_OPTIMIZER",p,"total",total,
                  "scored_targets_per_row",sum(mask),"logits",list(logits.shape))
            break
        assert found,("PERIOD_SAMPLE_MISSING",p)
    print("TRAINING_STEPS",0,"OPTIMIZERS_INSTANTIATED",0,"WEIGHTS_SAVED",False)

def time_estimate():
    path=ROOT/"benchmarks/v0.45_runs/seed4301_A.json"
    raw=json.loads(path.read_bytes())
    rate=raw["cycle3"]["wall_clock_seconds"]/raw["cycle3"]["examples"]
    # Upper-bound mechanical extrapolation only; 60k each M/N pretrain,
    # 60k each A/M/N cycle3; M eval multiple periods may cost more.
    five_phases=5*CAP*rate
    print("WALLCLOCK_V045_SAMPLE_SECONDS",raw["cycle3"]["wall_clock_seconds"],
          "EXAMPLES",raw["cycle3"]["examples"],"SECONDS_PER_EXAMPLE",rate)
    print("WALLCLOCK_ESTIMATE_EXTRAPOLATED",{
        "max_phase_work_at_v045_rate_per_seed_minutes":round(five_phases/60,1),
        "five_parallel_seed_pairs_all_at_cap_minutes":round(five_phases/60*2,1),
        "interpretation":"LOW-FIDELITY compute-only estimate; mixed-period T1 evaluation, installation, GitHub queue, CPU variance excluded. Preflight itself is shorter. No training approved."
    })

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--preflight-only",action="store_true",required=True)
    args=parser.parse_args()
    assert args.preflight_only
    start=time.perf_counter()
    torch.set_num_threads(2)
    spec,legacy=verify_frozen()
    sets=make_splits()
    inspect_audit(sets)
    verify_batch_and_model(sets,legacy)
    time_estimate()
    print("ENVIRONMENT_FULL_JSON",json.dumps(environment(),sort_keys=True),flush=True)
    audit_a1_exhaustive(sets,legacy)
    print("A2_PREFLIGHT_STRICT_MASK_INDEX_6_N_DRY_CHECK_200_PER_SEED",flush=True)
    print("V046_IN_RUNNER_PREFLIGHT_PASS_ZERO_OPTIMIZER_STEPS",
          "elapsed_seconds",round(time.perf_counter()-start,3),flush=True)
    print("STOP_AWAIT_OWNER_REVIEW_NO_TRAINING",flush=True)

if __name__=="__main__":
    main()
