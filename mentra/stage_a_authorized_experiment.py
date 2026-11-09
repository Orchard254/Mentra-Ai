"""Owner-approved 2026-11-09, exploratory Stage A, CPU-only neural experiment.

This is a NEW, scoped experiment; it does not invoke, change, or bypass the
Foundation V1 authorization gate or the earlier locked V2 preflight proposal.
The public V2 validation set is DEVELOPMENT ONLY, not a sealed test.
No data from public_reserved law pairs are materialized or evaluated.

The explicit manual ``--run-approved-stage-a`` switch is a record of an
external owner decision (this chat), NOT a password or authorization service.
Do not run in unapproved contexts.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import sys
from time import perf_counter

import torch
from torch.nn import functional as F

from mentra.relational_student import SharedRelationalStudent
from mentra.relation_study_v2 import (
    DEMONSTRATION_COUNTS, SELECTION_GEOMETRIES, TRAIN_GEOMETRIES,
    make_case, split,
)
from mentra.relation_study_v2_trial import (
    TrainCaseKey, canonical_train_case, planned_batches, train_keys,
    DevelopmentPrediction, score_development_predictions,
)
from mentra.relation_study_v2_controls import shuffled_target_control

STUDY = "MENTRA_STAGE_A_2026_11_09_OWNER_APPROVED_EXPLORATORY_V1"
SEEDS = (5201, 5202, 5203)
ARMS = ("source", "shuffled_targets")
EPOCHS = 8
BATCH_SIZE = 64
LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.0
CHECKPOINTS = (0, 2, 4, 8)
MODEL_PARAMETER_COUNT = 16588
THREADS = 2


@dataclass(frozen=True)
class Dataset:
    keys: tuple[TrainCaseKey, ...]
    indices: dict[TrainCaseKey, tuple[int, int]]
    inputs: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]


def prepare_training_data() -> Dataset:
    """Canonically validate and materialize ONLY permitted source train rows."""
    partition = split()
    training_pairs = set(partition.train)
    original = train_keys()
    if len(original) != 10368 or len(set(original)) != len(original):
        raise AssertionError("BAD_TRAIN_GRID")
    examples = {3: [], 6: []}
    queries = {3: [], 6: []}
    labels = {3: [], 6: []}
    offsets: dict[TrainCaseKey, tuple[int,int]] = {}
    for key in original:
        if (key.u, key.v) not in training_pairs or key.geometry not in TRAIN_GEOMETRIES:
            raise AssertionError("NONTRAIN_CASE_IN_SOURCE_GRID")
        c = canonical_train_case(key)
        if c.phase != "train" or (c.coefficients[0], c.coefficients[1]) != (key.u, key.v):
            raise AssertionError("CANONICAL_TRAIN_CASE_CHANGED")
        payload = c.learner_payload()
        if set(payload) != {"demonstrations", "query", "target"}:
            raise AssertionError("EXTRANEOUS_TRAIN_FEATURE")
        count = key.demonstrations
        offsets[key] = (count, len(labels[count]))
        examples[count].append(payload["demonstrations"])
        queries[count].append(payload["query"])
        labels[count].append(payload["target"])
    data = {n: (torch.tensor(examples[n], dtype=torch.long),
                torch.tensor(queries[n], dtype=torch.long),
                torch.tensor(labels[n], dtype=torch.long))
            for n in DEMONSTRATION_COUNTS}
    for n in DEMONSTRATION_COUNTS:
        if tuple(data[n][0].shape) != (5184, n, 3):
            raise AssertionError("TRAIN_TENSOR_SHAPE_MISMATCH")
    return Dataset(original, offsets, data)


@dataclass(frozen=True)
class DevStratum:
    geometry: str
    demonstration_count: int
    model_inputs: torch.Tensor
    query_inputs: torch.Tensor
    labels: torch.Tensor
    metadata: tuple[tuple[int, int, int], ...]


def prepare_development_data() -> tuple[DevStratum, ...]:
    """Development only: never generate or score public_reserved rows."""
    partition = split()
    if set(partition.train) & set(partition.selection):
        raise AssertionError("OVERLAPPING_LAW_SPLITS")
    rows=[]
    for geom in SELECTION_GEOMETRIES:
        for n in DEMONSTRATION_COUNTS:
            demos, query, targets, metadata = [], [], [], []
            for u,v in partition.selection:
                for c in range(12):
                    case=make_case("selection", (u,v,c), geom, n)
                    payload=case.learner_payload()
                    if set(payload) != {"demonstrations", "query", "target"}:
                        raise AssertionError("EXTRANEOUS_DEV_FEATURE")
                    demos.append(payload["demonstrations"])
                    query.append(payload["query"])
                    targets.append(payload["target"])
                    metadata.append((u,v,c))
            if len(demos) != 192:
                raise AssertionError("DEVELOPMENT_STRATUM_WRONG_SIZE")
            rows.append(DevStratum(geom,n,torch.tensor(demos,dtype=torch.long),
                                   torch.tensor(query,dtype=torch.long),
                                   torch.tensor(targets,dtype=torch.long),tuple(metadata)))
    if sum(len(row.labels) for row in rows) != 1536:
        raise AssertionError("INCOMPLETE_DEV_GRID")
    return tuple(rows)


def make_matched_model(seed: int) -> SharedRelationalStudent:
    if seed not in SEEDS or type(seed) is not int:
        raise ValueError("UNREGISTERED_EXPERIMENT_SEED")
    torch.manual_seed(seed)
    model = SharedRelationalStudent().cpu()
    params=sum(t.numel() for t in model.parameters())
    if params != MODEL_PARAMETER_COUNT:
        raise AssertionError("NEURAL_ARCHITECTURE_NOT_FROZEN")
    return model


def dev_report(model: SharedRelationalStudent,
               dev: tuple[DevStratum, ...]) -> dict:
    """Exact complete 1536-row development report; no optimizer/no sealed rows."""
    model.eval()
    pred_rows=[]
    with torch.inference_mode():
        for row in dev:
            # 192 examples per stratum in three uniform 64-case microbatches.
            for j in range(0, len(row.labels), BATCH_SIZE):
                logits = model(row.model_inputs[j:j+BATCH_SIZE],
                               row.query_inputs[j:j+BATCH_SIZE])
                predictions = logits.argmax(-1).tolist()
                for idx,pred in enumerate(predictions, start=j):
                    u,v,c = row.metadata[idx]
                    pred_rows.append(DevelopmentPrediction(
                        u,v,c,row.geometry,row.demonstration_count,int(pred)))
    if len(pred_rows) != 1536:
        raise AssertionError("MISSING_DEV_PREDICTIONS")
    result=score_development_predictions(tuple(pred_rows))
    if result["global_mastery_certified"] or result["total"]["n"] != 1536:
        raise AssertionError("DEV_CANNOT_CERTIFY_BREAKTHROUGH")
    return result


def run_experiment(output_dir: Path, *, seeds: tuple[int,...] = SEEDS,
                   epochs: int = EPOCHS) -> dict:
    """Explicitly owner-approved exploratory run; NOT the frozen Foundation gate.

    Caller must already have obtained external owner permission. No sealed test,
    no modification to Foundation V1 or immutable preflight authorization flags.
    """
    if seeds != SEEDS or epochs != EPOCHS:
        raise PermissionError("EXPLORE_ONLY_PRE_REGISTERED_STAGE_A_GRID")
    torch.set_num_threads(THREADS)
    torch.use_deterministic_algorithms(True)
    random.seed(20261109)
    output_dir.mkdir(parents=True, exist_ok=True)
    t0 = perf_counter()
    train = prepare_training_data()
    dev = prepare_development_data()
    data_seconds = perf_counter()-t0
    training_pairs = set(split().train)
    if set(split().selection) & training_pairs:
        raise AssertionError("SPLIT_LEAK_BEFORE_TRAIN")
    result={
        "study": STUDY,
        "scope": "OWNER_APPROVED_EXPLORATORY_STAGE_A_ONLY",
        "approval_source": "USER_EXPLICIT_APPROVAL_2026_11_09_CURRENT_CONVERSATION",
        "foundation_v1_unchanged": True,
        "dev_is_public_not_sealed": True,
        "terminal_rows_evaluated": 0,
        "torch_version":torch.__version__,
        "python_version":sys.version.split()[0],
        "cuda_used":False,
        "cpu_threads":torch.get_num_threads(),
        "deterministic_algorithms":True,
        "model_parameters":MODEL_PARAMETER_COUNT,
        "source_data_rows":len(train.keys),
        "development_rows":sum(len(x.labels) for x in dev),
        "epochs":EPOCHS,
        "batch_size":BATCH_SIZE,
        "optimizer":{"name":"AdamW","lr":LEARNING_RATE,
                     "weight_decay":WEIGHT_DECAY,"betas":[0.9,0.999],
                     "eps":1e-8,"scheduler":"none","clip_grad_norm":"none"},
        "seeds":list(seeds),
        "arms":list(ARMS),
        "evaluations_at_epochs":list(CHECKPOINTS),
        "initial_data_preparation_s":round(data_seconds,3),
        "runs":[],
    }
    for seed in seeds:
        control = shuffled_target_control(seed)
        if control.total != len(train.keys):
            raise AssertionError("CONTROL_DIFFERENT_TRAIN_EXPOSURE_COUNT")
        corrupt_by_n = {3:[],6:[]}
        for key in train.keys:
            corrupt_by_n[key.demonstrations].append(control.for_key(key))
        control_tensors={n:torch.tensor(corrupt_by_n[n],dtype=torch.long)
                         for n in DEMONSTRATION_COUNTS}
        # One initialization fingerprint: both arms must be bit-for-bit equal.
        initial = make_matched_model(seed)
        initial_state = {k:v.detach().clone() for k,v in initial.state_dict().items()}
        initialized_digest=sha256(b"".join(t.cpu().numpy().tobytes()
                                            for t in initial_state.values())).hexdigest()
        for arm in ARMS:
            model=make_matched_model(seed)
            if any(not torch.equal(v, initial_state[k])
                   for k,v in model.state_dict().items()):
                raise AssertionError("PAIRED_INITIALIZATION_MISMATCH")
            optimizer = torch.optim.AdamW(model.parameters(),lr=LEARNING_RATE,
                                          weight_decay=WEIGHT_DECAY)
            records=[]
            step_count=0
            presentations=0
            evaluation_predictions=0
            t_arm=perf_counter()
            at_zero=dev_report(model,dev)
            evaluation_predictions += 1536
            records.append({"epoch":0,"steps":0,"presentations":0,
                            "dev":at_zero})
            for epoch in range(EPOCHS):
                model.train()
                epoch_loss=0.0
                epoch_correct=0
                seen=0
                batches=planned_batches(seed,epoch)
                if len(batches)!=162:
                    raise AssertionError("PROPOSED_EPOCH_BATCH_GRID_CHANGED")
                for group in batches:
                    if len(group)!=BATCH_SIZE or len({x.demonstrations for x in group})!=1:
                        raise AssertionError("INVALID_OPTIMIZER_BATCH")
                    if any((x.u,x.v) not in training_pairs for x in group):
                        raise PermissionError("DEV_OR_RESERVED_CASE_IN_OPTIMIZER_BATCH")
                    n=group[0].demonstrations
                    index=torch.tensor([train.indices[x][1] for x in group],dtype=torch.long)
                    demos,queries,truth=train.inputs[n]
                    bx=demos.index_select(0,index)
                    bq=queries.index_select(0,index)
                    labels=(truth if arm=="source" else control_tensors[n]).index_select(0,index)
                    if bx.shape!=(BATCH_SIZE,n,3) or bq.shape!=(BATCH_SIZE,2):
                        raise AssertionError("MODEL_INPUT_SHAPE_CHANGED")
                    optimizer.zero_grad(set_to_none=True)
                    logits=model(bx,bq)
                    loss=F.cross_entropy(logits,labels)
                    if not bool(torch.isfinite(loss)):
                        raise AssertionError("NONFINITE_TRAINING_LOSS")
                    epoch_loss += float(loss.detach())*BATCH_SIZE
                    epoch_correct += int((logits.detach().argmax(-1)==labels).sum())
                    loss.backward()
                    optimizer.step()
                    step_count+=1
                    presentations+=BATCH_SIZE
                    seen+=BATCH_SIZE
                if seen!=10368 or step_count != (epoch+1)*162:
                    raise AssertionError("STEP_OR_CASE_ACCOUNTING_DRIFT")
                epoch_num=epoch+1
                rec={"epoch":epoch_num,"steps":step_count,
                     "presentations":presentations,
                     "train_preupdate_loss":epoch_loss/seen,
                     "train_preupdate_accuracy":epoch_correct/seen}
                if epoch_num in CHECKPOINTS:
                    rec["dev"]=dev_report(model,dev)
                    evaluation_predictions+=1536
                records.append(rec)
                print(f"PROGRESS seed={seed} arm={arm} epoch={epoch_num}/{EPOCHS} "
                      f"train_loss={rec['train_preupdate_loss']:.4f} "
                      f"train_accuracy={rec['train_preupdate_accuracy']:.4f}"+
                      (f" dev={rec['dev']['total']['accuracy']:.4f}"
                       f" dev_new={rec['dev']['by_stratum']['new_layout']['accuracy']:.4f}"
                       if 'dev' in rec else ''),flush=True)
            result["runs"].append({
                "seed":seed,"arm":arm,
                "paired_initialization_sha256":initialized_digest,
                "optimizer_steps_executed":step_count,
                "optimizer_example_presentations":presentations,
                "training_time_including_dev_s":round(perf_counter()-t_arm,3),
                "evaluation_predictions":evaluation_predictions,
                "records":records,
                "final_model_weights_sha256":sha256(
                    b"".join(p.detach().cpu().numpy().tobytes()
                             for p in model.state_dict().values())).hexdigest(),
            })
            # Write durable per-arm progress, not just terminal results.
            (output_dir/"stage_a_results.json").write_text(
                json.dumps(result,indent=2,sort_keys=True)+"\n",encoding="utf-8")
    result["completed_all_preregistered_arms"]=(len(result["runs"]) == len(seeds)*len(ARMS))
    result["total_optimizer_steps_executed"]=sum(x["optimizer_steps_executed"] for x in result["runs"])
    result["total_optimizer_presentations"]=sum(x["optimizer_example_presentations"] for x in result["runs"])
    result["total_dev_predictions"]=sum(x["evaluation_predictions"] for x in result["runs"])
    result["run_walltime_s"]=round(perf_counter()-t0,3)
    (output_dir/"stage_a_results.json").write_text(json.dumps(result,indent=2,sort_keys=True)+"\n",encoding="utf-8")
    return result


def main() -> None:
    parser=argparse.ArgumentParser()
    parser.add_argument("--run-approved-stage-a",action="store_true",
                        help="Must only be used after explicit owner authorization for exploratory Stage A")
    parser.add_argument("--output",required=True)
    args=parser.parse_args()
    if not args.run_approved_stage_a:
        raise PermissionError("EXPLICIT_OWNER_APPROVED_STAGE_A_INVOCATION_REQUIRED")
    res=run_experiment(Path(args.output))
    print(json.dumps({"study":res["study"],"total_steps":res["total_optimizer_steps_executed"],
                      "runs":len(res["runs"]),"completed":res["completed_all_preregistered_arms"]},
                     sort_keys=True),flush=True)


if __name__=="__main__":
    main()
