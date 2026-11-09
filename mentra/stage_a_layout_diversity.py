"""Exploratory Stage A extension: fixed-4 versus rotating-16 demonstration layouts.

Owner approved further CPU-only Mentra learning research, Nov 9, 2026.
This is NOT Foundation V1, not a sealed test, not a continual-learning result.
No change to original V2 definitions or previous Stage A experimental evidence.
Only execute optimizer through explicit --run-approved-layout-study CLI.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from random import Random
from time import perf_counter
import json
import sys

import torch
from torch.nn import functional as F

from mentra.relation_study_v2 import STUDY as V2_STUDY, split
from mentra.relation_study_v2_trial import TrainCaseKey, train_keys
from mentra.shared_relation_inducer import Relation, deterministic_episode
from mentra.stage_a_authorized_experiment import (
    BATCH_SIZE, EPOCHS, LEARNING_RATE, MODEL_PARAMETER_COUNT, THREADS,
    WEIGHT_DECAY, prepare_training_data, prepare_development_data,
    dev_report,
)
from mentra.relational_student import SharedRelationalStudent

STUDY = "MENTRA_STAGE_A_LAYOUT_DIVERSITY_2026_11_09_V1"
SEEDS = (5301, 5302, 5303)
ARMS = ("fixed4", "rotating16")
GEOMETRIES = tuple(f"g{i}" for i in range(16))
BASE_GEOMETRIES = GEOMETRIES[:4]
DEMO_COUNTS = (3, 6)
CHECKPOINTS = (0, 2, 4, 8)


def _rng(salt: str) -> Random:
    return Random(int.from_bytes(sha256(salt.encode("utf-8")).digest(), "big"))


def batches(seed: int, epoch: int) -> tuple[tuple[TrainCaseKey, ...], ...]:
    """Fresh deterministic paired batches; law/constant/count/order identical for arms."""
    if type(seed) is not int or seed not in SEEDS:
        raise ValueError("UNREGISTERED_LAYOUT_SEED")
    if type(epoch) is not int or epoch not in range(EPOCHS):
        raise ValueError("UNREGISTERED_LAYOUT_EPOCH")
    keys = train_keys()
    out = []
    for count in DEMO_COUNTS:
        sub = [k for k in keys if k.demonstrations == count]
        _rng(f"{STUDY}|batches|{seed}|{epoch}|{count}").shuffle(sub)
        if len(sub) != 5184:
            raise AssertionError("INVALID_TRAIN_LAW_COUNT")
        out.extend(tuple(sub[i:i + BATCH_SIZE]) for i in range(0,len(sub),BATCH_SIZE))
    _rng(f"{STUDY}|batches|{seed}|{epoch}|batch-order").shuffle(out)
    if len(out)!=162 or any(len(batch)!=64 or len({k.demonstrations for k in batch})!=1 for batch in out):
        raise AssertionError("INVALID_HOMOGENEOUS_BATCHES")
    if len(set(k for group in out for k in group)) != 10368:
        raise AssertionError("DUPLICATE_OR_MISSING_TRAIN_CASES")
    return tuple(out)


def geometry_map(seed: int, epoch: int, count: int, arm: str) -> dict[str, str]:
    """Same mapping for ALL laws in a seed/epoch/count; no rule-ID side channel.

    Rotating16 covers all 16 layouts once per count over 4 epochs, then repeats.
    Each original g0..g3 slot is mapped to exactly one layout per epoch.
    """
    if arm not in ARMS:
        raise ValueError("UNREGISTERED_ARM")
    if type(seed) is not int or seed not in SEEDS or type(epoch) is not int or epoch not in range(EPOCHS):
        raise ValueError("UNREGISTERED_SEED_OR_EPOCH")
    if count not in DEMO_COUNTS or type(count) is not int:
        raise ValueError("UNREGISTERED_DEMO_COUNT")
    if arm == "fixed4":
        return dict(zip(BASE_GEOMETRIES, BASE_GEOMETRIES))
    source = list(GEOMETRIES)
    _rng(f"{STUDY}|geometry-permutation|{seed}|{count}").shuffle(source)
    assigned = source[(epoch%4)*4:((epoch%4)+1)*4]
    if len(set(assigned)) != 4:
        raise AssertionError("DUPLICATED_GEOMETRY_SLOTS")
    return dict(zip(BASE_GEOMETRIES, assigned))


@lru_cache(maxsize=64)
def template(geom: str, count: int) -> tuple[tuple[tuple[int,int],...], tuple[int,int]]:
    if geom not in GEOMETRIES or count not in DEMO_COUNTS:
        raise ValueError("UNREGISTERED_TRAIN_GEOMETRY")
    # The V2 generator's seed never includes hidden coefficients or targets.
    case_id = f"{V2_STUDY}|geometry|{geom}|n{count}"
    examples, query, answer = deterministic_episode(
        Relation(0,0,0), case_id, demonstration_count=count)
    if answer != 0:
        raise AssertionError("ZERO_LAW_INCONSISTENT")
    coords = tuple((row.a,row.b) for row in examples)
    if query in coords or len(set(coords)) != count:
        raise AssertionError("GEOMETRY_LEAKAGE")
    return coords, query


@dataclass(frozen=True)
class Bank:
    dataset: object
    lookup: dict[tuple[str,int], tuple[torch.Tensor,torch.Tensor,torch.Tensor]]


def prepare_bank() -> Bank:
    """Build law-dependent outputs on geometry-independent query locations.

    Full exact equality with canonical V2 inputs checked for all fixed4 cases.
    No evaluation/reserved laws are enumerated here.
    """
    original = prepare_training_data()
    train_pairs = set(split().train)
    if any((k.u,k.v) not in train_pairs for k in original.keys):
        raise AssertionError("HELDOUT_LAW_ENTERED_TRAIN_BANK")
    output = {}
    for n in DEMO_COUNTS:
        keys = tuple(k for k in original.keys if k.demonstrations == n)
        if len(keys)!=5184:
            raise AssertionError("WRONG_DEMO_STRATUM_COUNT")
        coeff = torch.tensor([(k.u,k.v,k.c) for k in keys], dtype=torch.long)
        for geom in GEOMETRIES:
            positions,query = template(geom,n)
            xy = torch.tensor(positions, dtype=torch.long)
            targets=(coeff[:,0,None]*xy[None,:,0] +
                     coeff[:,1,None]*xy[None,:,1]+coeff[:,2,None]) % 12
            demo = torch.cat((xy.unsqueeze(0).expand(len(keys),-1,-1),
                              targets.unsqueeze(-1)),dim=2).contiguous()
            queries = torch.tensor(query,dtype=torch.long).unsqueeze(0).expand(len(keys),-1).clone()
            label = (coeff[:,0]*query[0]+coeff[:,1]*query[1]+coeff[:,2]) % 12
            output[(geom,n)] = (demo,queries,label)
    for n in DEMO_COUNTS:
        for i,k in enumerate(key for key in original.keys if key.demonstrations==n):
            a,b,c=output[(k.geometry,n)]
            x,y,z=original.inputs[n]
            if (not torch.equal(a[i],x[i]) or not torch.equal(b[i],y[i])
                    or not torch.equal(c[i],z[i])):
                raise AssertionError("DIVERSITY_BANK_DIFFERS_FROM_CANONICAL_V2")
    return Bank(original, output)


def assemble(batch: tuple[TrainCaseKey,...], arm: str, seed:int, epoch:int, bank:Bank):
    """Only the public geometry mapping changes by arm; same law key/order."""
    if arm not in ARMS or len(batch)!=BATCH_SIZE or len({k.demonstrations for k in batch})!=1:
        raise ValueError("INVALID_LAYOUT_BATCH")
    n = batch[0].demonstrations
    mapping = geometry_map(seed,epoch,n,arm)
    demos=torch.empty((BATCH_SIZE,n,3), dtype=torch.long)
    queries=torch.empty((BATCH_SIZE,2),dtype=torch.long)
    labels=torch.empty((BATCH_SIZE,),dtype=torch.long)
    for slot,geom in mapping.items():
        pos=[i for i,k in enumerate(batch) if k.geometry==slot]
        if not pos:
            continue
        indices=torch.tensor([bank.dataset.indices[batch[i]][1] for i in pos],dtype=torch.long)
        dest=torch.tensor(pos,dtype=torch.long)
        a,b,c=bank.lookup[(geom,n)]
        demos[dest]=a.index_select(0,indices)
        queries[dest]=b.index_select(0,indices)
        labels[dest]=c.index_select(0,indices)
    if demos.shape != (BATCH_SIZE,n,3) or queries.shape != (BATCH_SIZE,2):
        raise AssertionError("CORRUPTED_INPUT_SHAPE")
    return demos,queries,labels


def new_model(seed:int)->SharedRelationalStudent:
    if type(seed) is not int or seed not in SEEDS:
        raise ValueError("UNREGISTERED_LAYOUT_MODEL_SEED")
    torch.manual_seed(seed)
    model=SharedRelationalStudent().cpu()
    if sum(p.numel() for p in model.parameters())!=MODEL_PARAMETER_COUNT:
        raise AssertionError("PARAMETER_COUNT_DRIFT")
    return model


def run(output_dir:Path)->dict:
    """Execute only after owner approval and committed preregistration."""
    torch.set_num_threads(THREADS)
    torch.use_deterministic_algorithms(True)
    t0=perf_counter()
    bank=prepare_bank()
    split_train_pairs = set(split().train)
    dev=prepare_development_data()
    output_dir.mkdir(parents=True,exist_ok=True)
    result={
        "study":STUDY,
        "approval_scope":"CONTINUATION_OF_EXPLICIT_OWNER_APPROVAL_FOR_EXPLORATORY_CPU_STAGE_A",
        "experiment_design":"FOUR_FIXED_LAYOUTS_VS_SIXTEEN_ROTATING_LAYOUTS",
        "confirmatory":False,
        "foundation_v1_unchanged":True,
        "seeds":list(SEEDS),"arms":list(ARMS),"epochs":EPOCHS,
        "checkpoints":list(CHECKPOINTS),"source_training_laws":1296,
        "development_laws":192,"terminal_rows_evaluated":0,
        "source_train_rows_per_epoch":10368,"dev_rows_per_eval":1536,
        "model_parameters":MODEL_PARAMETER_COUNT,"cpu_threads":THREADS,
        "torch_version":torch.__version__,"python_version":sys.version.split()[0],
        "optimizer":{"name":"AdamW","lr":LEARNING_RATE,"weight_decay":WEIGHT_DECAY,
                     "betas":[0.9,0.999],"eps":1e-8,"scheduler":None},
        "input_bank_cases":len(bank.dataset.keys),"runs":[],
    }
    for seed in SEEDS:
        for arm in ARMS:
            model=new_model(seed)
            initial_digest=sha256(b"".join(p.detach().numpy().tobytes()
                          for p in model.state_dict().values())).hexdigest()
            optimizer=torch.optim.AdamW(model.parameters(),lr=LEARNING_RATE,
                                        weight_decay=WEIGHT_DECAY)
            steps=0;exposures=0;eval_preds=0
            rec=[];t_arm=perf_counter()
            initial=dev_report(model,dev)
            eval_preds+=1536
            rec.append({"epoch":0,"dev":initial,"steps":0,"exposures":0})
            for epoch in range(EPOCHS):
                model.train()
                loss_sum=0.0;correct=0
                for batch in batches(seed,epoch):
                    if any((k.u,k.v) not in split_train_pairs for k in batch):
                        raise PermissionError("DEVELOPMENT_LAW_AT_OPTIMIZER_BOUNDARY")
                    demos,queries,targets=assemble(batch,arm,seed,epoch,bank)
                    optimizer.zero_grad(set_to_none=True)
                    logits=model(demos,queries)
                    loss=F.cross_entropy(logits,targets)
                    if not bool(torch.isfinite(loss)):
                        raise AssertionError("NONFINITE_GRADIENT_OBJECTIVE")
                    loss_sum+=float(loss.detach())*64
                    correct+=int((logits.detach().argmax(-1)==targets).sum())
                    loss.backward()
                    optimizer.step()
                    steps+=1;exposures+=64
                record={"epoch":epoch+1,"steps":steps,"exposures":exposures,
                        "train_preupdate_loss":loss_sum/10368,
                        "train_preupdate_accuracy":correct/10368}
                if epoch+1 in CHECKPOINTS:
                    record["dev"]=dev_report(model,dev)
                    eval_preds+=1536
                rec.append(record)
                print("PROGRESS", "seed",seed,"arm",arm,"epoch",epoch+1,
                      "loss",round(record["train_preupdate_loss"],4),
                      "train",round(record["train_preupdate_accuracy"],4),
                      "dev_new",round(record["dev"]["by_stratum"]["new_layout"]["accuracy"],4)
                        if "dev" in record else "not_checked",flush=True)
            if steps!=1296 or exposures!=82944 or eval_preds!=6144:
                raise AssertionError("ACTUAL_COST_MISMATCH")
            result["runs"].append({"seed":seed,"arm":arm,
               "initialization_sha256":initial_digest,"steps":steps,
               "presentations":exposures,"evaluation_predictions":eval_preds,
               "seconds":round(perf_counter()-t_arm,3),"records":rec,
               "last_weights_sha256":sha256(b"".join(p.detach().numpy().tobytes()
                         for p in model.state_dict().values())).hexdigest()})
            (output_dir/"layout_diversity_results.json").write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")
    result["completed_all_arms"]=len(result["runs"])==6
    result["optimizer_steps_executed"]=sum(r["steps"] for r in result["runs"])
    result["optimizer_examples_presented"]=sum(r["presentations"] for r in result["runs"])
    result["evaluation_predictions"]=sum(r["evaluation_predictions"] for r in result["runs"])
    result["wall_s"]=round(perf_counter()-t0,3)
    (output_dir/"layout_diversity_results.json").write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")
    return result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--run-approved-layout-study",action="store_true")
    parser.add_argument("--output",required=True)
    args=parser.parse_args()
    if not args.run_approved_layout_study:
        raise PermissionError("EXPLICIT_OWNER_APPROVED_EXPLORATORY_STAGE_A_ONLY")
    result=run(Path(args.output))
    print(json.dumps({"completed":result["completed_all_arms"],
        "steps":result["optimizer_steps_executed"],
        "runs":len(result["runs"]),"wall_s":result["wall_s"]}))


if __name__=="__main__":
    main()
