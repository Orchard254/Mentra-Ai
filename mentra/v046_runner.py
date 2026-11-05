"""V0.46 a2: preregistered CPU experiment. Never save weights or publish partial scores.

Training is gated by a separately completed zero-optimizer audit and the
calibration gate artifact. This runner does not change the frozen base or a1.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from .forward_transfer_v041 import (
    ALPHABET, BATCH, CFG, GRID, LR, PASS, build_cases, build_eval_cells,
    new_model, score, t2_triplets,
)
from .constant_position_offset_pilot_v039 import forward_with_offsets
from .sequence_rules_v040 import generate
from .v042_runner import weight_digest, stream_prefix
from .v045_runner import environment, terminal_predictions, grouped, digest
from .v046_preflight import (
    ROOT, SPEC, REPAIRED, SPEC_BLOB, A2_BLOB, A2_COMMIT, CAP, PERIODS,
    make_splits, pick_train_tuple, generate_period, score_mask,
    random_control_rows, verify_frozen, durable_streak, sha, git,
)

SEEDS = tuple(range(4401, 4411))
CALIBRATION_SEEDS = tuple(range(4490, 4500))
MAIN_ARMS = ("A", "M", "N", "A_idx3")
PERSIST_FOLLOWUPS = 10


def verify_source():
    """Non-negotiable precommit and unmodified pinned base/a1/a2 gate."""
    spec, legacy = verify_frozen()
    assert git("rev-parse","HEAD:benchmarks/v0.46_preregistered_thresholds.json") == SPEC_BLOB
    assert git("rev-parse","HEAD:benchmarks/v0.46_amendment_a2_2026-11-05.md") == A2_BLOB
    assert git("merge-base","--is-ancestor",A2_COMMIT,"HEAD") == ""
    assert spec["grid_examples"] == GRID == 250
    assert spec["batch_size"] == BATCH == 25 and spec["learning_rate"] == LR == 0.0005
    assert str(CFG) == spec["architecture"]
    assert len(legacy["train_cycle3"]) == 990 and len(legacy["heldout_cycle3"]) == 330
    return spec,legacy


def prepare_cycle_cells(legacy):
    _, cycle, _, keys = build_eval_cells(legacy)
    sealed = json.loads((ROOT/"benchmarks/v0.42_amended_thresholds_a3_2026-11-05.json").read_text())["a3_sealed_T2"]["triples"]
    assert len(keys) == len(sealed) == 24 and len(set(sealed)) == 24
    assert set(sealed).isdisjoint(keys) and set(sealed).isdisjoint(legacy["heldout_cycle3"])
    return {"T1":cycle["T1"], "T2":cycle["T2"],
            "T2b":build_cases("cycle3",keys,range(25,48)),
            "SEALED":build_cases("cycle3",sealed,range(48,65)),
            "seen_keys":keys,"sealed_keys":sealed}


def prepare_pretrain_cells(sets):
    result={}
    for p in PERIODS:
        group={}
        for total in range(2*p+1,25):
            seqs=[generate_period(w,total) for w in sets[p]["heldout_ordered_eval"]]
            x=torch.tensor([[ord(z) for z in seq[:-1]] for seq in seqs],dtype=torch.long)
            y=torch.tensor([ord(seq[-1]) for seq in seqs],dtype=torch.long)
            group[str(total)]=(x,y)
        result[p]=group
    return result


def terminal_period_cases(model, words, p, lengths):
    """Per-case unrestricted argmax bytes (not just aggregate scores)."""
    rows=[]
    model.eval()
    with torch.inference_mode():
        for total in lengths:
            for offset in range(0,len(words),330):
                keys=words[offset:offset+330]
                if not keys: continue
                seqs=[generate_period(w,total) for w in keys]
                x=torch.tensor([[ord(c) for c in z[:-1]] for z in seqs],dtype=torch.long)
                logits,_=model(x)
                preds=logits[:,-1,:].argmax(-1).tolist()
                for key,seq,pred in zip(keys,seqs,preds):
                    rows.append({"symbols_key":key,"period":p,"total_length":total,
                                 "target_absolute_index":total-1,
                                 "answer_index":(total-1)%p,
                                 "target_byte":ord(seq[-1]),
                                 "predicted_byte":int(pred),
                                 "prefix_ambiguity_diagnostic":bool(p==3 and total-1<6)})
    return rows


def accuracy(cases):
    n=len(cases)
    c=sum(r["target_byte"]==r["predicted_byte"] for r in cases)
    return {"n":n,"correct":c,"u_accuracy":c/n if n else None}


def phase_cycle3(model, seed, train_words, cells, *, strict:bool):
    """V0.45 frozen stream/offsets and threshold; strict a2 mask j>=6.

    Total=6 has zero scored tokens under a2. Consume 25 exposures and RNG,
    but skip optimizer.zero_grad/backward/step; do not redraw or apply decay.
    """
    opt=torch.optim.AdamW(model.parameters(),lr=LR)
    rng=random.Random(seed*1499+1234)
    start=time.perf_counter()
    examples=steps=zero_scored_batches=0
    curve=[];streak=0;broken=[];first_pass=None;acquisition=None
    grad_hits=torch.zeros(64,dtype=torch.int64)
    start_index=6 if strict else 3
    while examples<CAP:
        model.train()
        total=rng.randint(6,24)
        words=[rng.choice(train_words) for _ in range(BATCH)]
        rows=[generate("cycle3",w,total) for w in words]
        x=torch.tensor([[ord(c) for c in seq[:-1]] for seq in rows],dtype=torch.long)
        y=torch.tensor([[ord(c) for c in seq[1:]] for seq in rows],dtype=torch.long)
        offsets=torch.tensor([rng.randint(0,64-(total-1)) for _ in range(BATCH)],dtype=torch.long)
        batch_loss=None
        if total>start_index:
            logits,_=forward_with_offsets(model,x,offsets)
            # target absolute index j is at y[:,j-1]; j>=6 maps to y[:,5:]
            cut=start_index-1
            loss=F.cross_entropy(logits[:,cut:,:].reshape(-1,256),y[:,cut:].reshape(-1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            grad_hits += (model.position_embedding.weight.grad.abs().sum(-1)>0).to(torch.int64)
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
            opt.step()
            steps+=1
            batch_loss=float(loss.item())
        else:
            assert strict and total==6
            zero_scored_batches+=1
        examples+=BATCH
        if examples%GRID: continue
        t1=score(model,cells["T1"])
        good=t1["u_accuracy"]>=PASS
        if good:
            if first_pass is None: first_pass=examples
            streak+=1
        else:
            if streak: broken.append({"failure_at":examples,"preceding_passing_grid_points":streak})
            streak=0
        curve.append({"examples":examples,"train_batch_loss":batch_loss,
                      "T1":t1,"T1_at_least_095":bool(good)})
        if examples%2500==0:
            print("V046_CYCLE3_PROGRESS_NO_SCORES",seed,
                  "STRICT" if strict else "IDX3",examples,flush=True)
        if streak==PERSIST_FOLLOWUPS+1:
            acquisition=examples-PERSIST_FOLLOWUPS*GRID
            assert curve[-11]["examples"]==acquisition
            break
    assert examples<=CAP and len(curve)==examples//GRID
    assert steps+zero_scored_batches==examples//BATCH
    final={k:score(model,cells[k]) for k in ("T1","T2","T2b","SEALED")}
    t1cases=terminal_predictions(model,list(cells["T1"][str(7)][1].new_empty((0,)).tolist()),range(7,8)) if False else None
    short=terminal_period_cases(model, cells["heldout_keys"],3,range(4,7))
    long=terminal_period_cases(model, cells["heldout_keys"],3,range(7,25))
    t2=terminal_predictions(model,cells["seen_keys"],range(48,65))
    t2b=terminal_predictions(model,cells["seen_keys"],range(25,48))
    sealed=terminal_predictions(model,cells["sealed_keys"],range(48,65))
    assert len(short)==990 and len(long)==5940
    assert len(t2)==len(sealed)==408 and len(t2b)==552
    assert accuracy(long)["correct"]==final["T1"]["u"]
    assert accuracy(t2)["correct"]==final["T2"]["u"]
    assert accuracy(t2b)["correct"]==final["T2b"]["u"]
    assert accuracy(sealed)["correct"]==final["SEALED"]["u"]
    return {"examples":examples,"optimizer_steps":steps,
            "zero_scored_length6_batches":zero_scored_batches,
            "scored_target_start_absolute_index":start_index,
            "acquisition_examples":acquisition,"right_censored":acquisition is None,
            "first_single_T1_pass_examples":first_pass,
            "t1_persistence_failures":broken,"curve":curve,
            "final_T1":final["T1"],"final_T2":final["T2"],
            "final_T2b":final["T2b"],"sealed_T2_once_at_terminal":final["SEALED"],
            "terminal_case_predictions":{"T1":long,"T1_short_diagnostic":short,
                "T2":t2,"T2b":t2b,"sealed_T2":sealed},
            "target_index_bands":{"indices_3_to_5_ambiguous_diagnostic":accuracy(short),
                                  "indices_6_plus":accuracy(long)},
            "terminal_stratification_by_answer_index":{"T2":grouped(t2),
                                                        "T2b":grouped(t2b),
                                                        "sealed_T2":grouped(sealed)},
            "per_position_gradient_step_counts":grad_hits.tolist(),
            "wall_clock_seconds":time.perf_counter()-start}


def apply_pretrain_step(model,opt,rows,offsets,mask):
    total=len(rows[0]);assert len(rows)==BATCH and len(mask)==total-1
    assert any(mask),("UNSCORED_PRETRAIN_BATCH",total)
    x=torch.tensor([[ord(c) for c in seq[:-1]] for seq in rows],dtype=torch.long)
    y=torch.tensor([[ord(c) for c in seq[1:]] for seq in rows],dtype=torch.long)
    off=torch.tensor(offsets,dtype=torch.long)
    mask_tensor=torch.tensor(mask,dtype=torch.bool)
    model.train()
    logits,_=forward_with_offsets(model,x,off)
    loss=F.cross_entropy(logits[:,mask_tensor,:].reshape(-1,256),
                         y[:,mask_tensor].reshape(-1))
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
    opt.step()
    return float(loss.item())


def phase_pretrain_mn(seed, model_m, model_n, sets, cells):
    """One joint batch generator drives M and matched N; end on M streak/cap."""
    rng=random.Random(seed*4601+46)
    opt_m=torch.optim.AdamW(model_m.parameters(),lr=LR)
    opt_n=torch.optim.AdamW(model_n.parameters(),lr=LR)
    examples=0;curve=[];streaks={p:0 for p in PERIODS}
    first={p:None for p in PERIODS};complete={p:False for p in PERIODS}
    last_m=last_n=None
    t0=time.perf_counter()
    while examples<CAP:
        idx=examples//BATCH
        p=rng.choice(PERIODS)
        total=rng.randint(2*p+1,24)
        keys=[pick_train_tuple(rng,sets[p]["train_unordered"]) for _ in range(BATCH)]
        rows=[generate_period(w,total) for w in keys]
        offsets=[rng.randint(0,64-(total-1)) for _ in range(BATCH)]
        mask=score_mask(p,total)
        mb=(p,total,keys,rows,offsets,mask)
        nb=random_control_rows(seed,idx,mb)
        assert (nb["p_for_mask_only"],nb["total"],nb["offsets"],nb["loss_mask"])==(p,total,offsets,mask)
        assert len(nb["rows"])==BATCH and all(len(x)==total and set(x)<=set(ALPHABET)
                                             for x in nb["rows"])
        assert nb["rows"]!=rows
        last_m=apply_pretrain_step(model_m,opt_m,rows,offsets,mask)
        last_n=apply_pretrain_step(model_n,opt_n,nb["rows"],nb["offsets"],nb["loss_mask"])
        examples+=BATCH
        if examples%GRID:continue
        evals={q:score(model_m,cells[q]) for q in PERIODS}
        passes={q:evals[q]["u_accuracy"]>=PASS for q in PERIODS}
        for q in PERIODS:
            streaks[q]=(streaks[q]+1) if passes[q] else 0
            if streaks[q]>=PERSIST_FOLLOWUPS+1 and not complete[q]:
                first[q]=examples-PERSIST_FOLLOWUPS*GRID
                complete[q]=True
        curve.append({"examples":examples,"train_loss_M":last_m,
                      "train_loss_N":last_n,"T1_by_period":{str(q):evals[q] for q in PERIODS},
                      "passed_T1_by_period":{str(q):passes[q] for q in PERIODS}})
        if examples%2500==0:print("V046_MN_PRETRAIN_PROGRESS_NO_SCORES",seed,examples,flush=True)
        if all(complete.values()):break
    assert examples<=CAP and examples%BATCH==0
    assert len(curve)==examples//GRID
    assert all(bool(first[q] is not None)==complete[q] for q in PERIODS)
    summary={"examples":examples,"optimizer_steps_M":examples//BATCH,
             "optimizer_steps_N":examples//BATCH,
             "all_periods_complete":all(complete.values()),
             "PRETRAIN_INCOMPLETE":not all(complete.values()),
             "period_first_durable_acquisition":{str(q):first[q] for q in PERIODS},
             "period_durable":{str(q):complete[q] for q in PERIODS},
             "curve":curve,"wall_clock_seconds":time.perf_counter()-t0,
             "n_control_iid_with_replacement":True,
             "n_exact_metadata_match_all_batches":True,
             "random_control_seed_formula":"seed*7817+57+batch_index"}
    return summary


def zero_shot(model, legacy, sets):
    p3=terminal_period_cases(model,legacy["heldout_cycle3"],3,range(7,25))
    p6=terminal_period_cases(model,sets[6]["heldout_ordered_eval"],6,range(13,25))
    return {"period3":{"accuracy":accuracy(p3),"cases":p3},
            "period6":{"accuracy":accuracy(p6),"cases":p6}}


def validate_gate(raw:bytes):
    gate=json.loads(raw)
    assert gate["version"]=="V0.46-a2-calibration-gate"
    assert gate["calibration_count"]==10 and gate["proceed"] is True
    assert gate["calibration_median"]<=20000
    assert gate["scratch_sanity_band"]["low"]==0.6*gate["calibration_median"]
    assert gate["scratch_sanity_band"]["high"]==1.6*gate["calibration_median"]
    return gate


def record(seed,arm,cycle,pretraining,init_digest,shared_stream, *, zero=None, gate=None):
    return {"version":"V0.46","amendment":"a2","seed":seed,"arm":arm,
            "preregistered_protocol_blob_sha1":SPEC_BLOB,
            "amendment_a2_blob_sha1":A2_BLOB,"amendment_a2_commit":A2_COMMIT,
            "frozen_split_sha256":sha(REPAIRED.read_bytes()),"architecture_repr":str(CFG),
            "batch_size":BATCH,"learning_rate":LR,"optimizer":"AdamW",
            "random_offsets":True,
            "pretraining":pretraining,
            "pretraining_examples":pretraining["examples"] if pretraining is not None else 0,
            "pretraining_censored":not pretraining["all_periods_complete"] if pretraining is not None else None,
            "total_training_examples":cycle["examples"]+(pretraining["examples"] if pretraining is not None else 0),
            "zero_shot":zero,"cycle3":cycle,"environment":environment(),
            "initial_weights_sha256":init_digest,
            "shared_first100_example_sha256":shared_stream[0],
            "shared_first100_offsets_sha256":shared_stream[1],
            "calibration_band":gate["scratch_sanity_band"] if gate else None,
            "weights_saved":False}


def save_stage(out:Path, row):
    seed,arm=row["seed"],row["arm"]
    folder=out/("seed%d_%s"%(seed,arm))
    folder.mkdir(parents=True,exist_ok=False)
    raw=(json.dumps(row,sort_keys=True,separators=(",",":"),ensure_ascii=True,allow_nan=False)+"\n").encode()
    target=folder/"result.json"
    with target.open("xb") as f:
        f.write(raw);f.flush();os.fsync(f.fileno())
    manifest={"seed":seed,"arm":arm,"sha256":digest(raw),
              "protocol_blob_sha1":SPEC_BLOB,"a2_blob_sha1":A2_BLOB,
              "weights_saved":False}
    (folder/"manifest.json").write_text(json.dumps(manifest,sort_keys=True)+"\n")
    assert digest(target.read_bytes())==manifest["sha256"]
    print("V046_RECORD_STAGED_NO_GIT_PUSH_NO_SCORES",seed,arm,manifest["sha256"],flush=True)


def calibration(seed,out):
    assert seed in CALIBRATION_SEEDS
    _,legacy=verify_source()
    torch.set_num_threads(2)
    cycle=prepare_cycle_cells(legacy);cycle["heldout_keys"]=legacy["heldout_cycle3"]
    init=weight_digest(new_model(seed))
    shared=stream_prefix(seed,True,legacy["train_cycle3"])
    model=new_model(seed)
    assert weight_digest(model)==init
    phase=phase_cycle3(model,seed,legacy["train_cycle3"],cycle,strict=True)
    row=record(seed,"A_cal",phase,None,init,shared)
    save_stage(out,row)


def main_seed(seed,out,gate_bytes):
    assert seed in SEEDS
    gate=validate_gate(gate_bytes)
    _,legacy=verify_source()
    sets=make_splits()
    torch.set_num_threads(2)
    cycle=prepare_cycle_cells(legacy);cycle["heldout_keys"]=legacy["heldout_cycle3"]
    pre_cells=prepare_pretrain_cells(sets)
    init=weight_digest(new_model(seed))
    shared=stream_prefix(seed,True,legacy["train_cycle3"])
    # Independent reconstructions from the same initialization and exact stream.
    mA=new_model(seed);mAidx=new_model(seed)
    mM=new_model(seed);mN=new_model(seed)
    assert len({weight_digest(x) for x in (mA,mAidx,mM,mN)})==1
    a=phase_cycle3(mA,seed,legacy["train_cycle3"],cycle,strict=True)
    save_stage(out,record(seed,"A",a,None,init,shared,gate=gate))
    aidx=phase_cycle3(mAidx,seed,legacy["train_cycle3"],cycle,strict=False)
    save_stage(out,record(seed,"A_idx3",aidx,None,init,shared,gate=gate))
    pre=phase_pretrain_mn(seed,mM,mN,sets,pre_cells)
    mzero=zero_shot(mM,legacy,sets)
    mc=phase_cycle3(mM,seed,legacy["train_cycle3"],cycle,strict=True)
    save_stage(out,record(seed,"M",mc,pre,init,shared,zero=mzero,gate=gate))
    nc=phase_cycle3(mN,seed,legacy["train_cycle3"],cycle,strict=True)
    save_stage(out,record(seed,"N",nc,pre,init,shared,gate=gate))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--mode",choices=("calibration","main"),required=True)
    parser.add_argument("--seed",type=int,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--calibration-gate",type=Path)
    args=parser.parse_args()
    os.chdir(ROOT)
    torch.set_num_threads(2)
    if args.mode=="calibration":
        assert args.calibration_gate is None
        calibration(args.seed,args.out)
    else:
        assert args.calibration_gate is not None
        main_seed(args.seed,args.out,args.calibration_gate.read_bytes())


if __name__=="__main__":
    main()
