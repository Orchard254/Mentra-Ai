"""V0.17: minimal *in-sample* four-role learnability sanity test.

A deliberate overfit experiment, NOT a generalization benchmark. It excludes
old-skill rehearsal to isolate capacity/objective/greedy decoding, never saves
or promotes model weights, and logs both answer-byte and whole-sentence fit.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import torch

from .compositional_curriculum import load_model
from .order_curriculum import NEW_SKILLS, QUESTIONS
from .qa_data import QAExample
from .syntax_curriculum import batched_answers
from .teach import qa_batch
from .tokenizer import ByteTokenizer
from .workflow import digest

VERSION = "mentra-v0.17-tiny-in-sample-learnability-v1"
SOURCE = "checkpoints/seed1012/mentra-v0.10-contrastive.pt"
# Two complete event pairs, each in both counterfactual orders (4 sentences).
PAIRS = (
    ("abcde", "bcdef", "efghi", "fghia"),
    ("cdefg", "defgh", "ghiab", "hiabc"),
)
FORMAT = "{a1}:{b1}; {a2}:{b2}."
SEED = 1717
STEPS = 400
EVAL_EVERY = 20
LR = 0.001
CLIP_NORM = 1.0
CONTEXT_REQUIRED = 64
EXPECTED_SENTENCES = 4
EXPECTED_EXAMPLES = 16


def sha_json(data: dict) -> str:
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def dataset() -> list[QAExample]:
    samples = []
    for a1, a2, b1, b2 in PAIRS:
        for x1, x2, y1, y2 in ((a1, a2, b1, b2), (a2, a1, b2, b1)):
            sentence = FORMAT.format(a1=x1, a2=x2, b1=y1, b2=y2)
            answers = {"first_who": x1, "last_who": x2,
                       "first_action": y1, "last_action": y2}
            for skill in NEW_SKILLS:
                sample = QAExample(sentence + "\n" + QUESTIONS[skill], answers[skill], skill, sentence)
                if len((sample.prompt + sample.answer + "\n").encode()) > CONTEXT_REQUIRED + 1:
                    raise ValueError("Sample exceeds 64-byte context")
                samples.append(sample)
    validate_dataset(samples)
    return samples


def validate_dataset(rows: list[QAExample]) -> None:
    if len(rows) != EXPECTED_EXAMPLES:
        raise ValueError("Wrong number of in-sample questions")
    if any(len((e.prompt + e.answer + "\n").encode()) > CONTEXT_REQUIRED + 1 for e in rows):
        raise ValueError("Context overflow")
    sentences = {e.sentence for e in rows}
    if len(sentences) != EXPECTED_SENTENCES:
        raise ValueError("Repeated or missing counterfactual sentences")
    per_sentence = {}
    for row in rows:
        roles = per_sentence.setdefault(row.sentence, {})
        if row.skill in roles:
            raise ValueError("Duplicate role")
        if not row.prompt.endswith("\n" + QUESTIONS[row.skill]):
            raise ValueError("Question/label mismatch")
        roles[row.skill] = row.answer
    if any(set(x) != set(NEW_SKILLS) for x in per_sentence.values()):
        raise ValueError("Missing role")
    expected_pairing = {}
    for a1, a2, b1, b2 in PAIRS:
        if a1 == a2 or b1 == b2 or len({a1,a2,b1,b2}) != 4:
            raise ValueError("Ambiguous actor/action pair")
        for x1,x2,y1,y2 in ((a1,a2,b1,b2),(a2,a1,b2,b1)):
            sentence = FORMAT.format(a1=x1,a2=x2,b1=y1,b2=y2)
            expected_pairing[sentence] = (x1,x2,y1,y2)
    if len(expected_pairing) != EXPECTED_SENTENCES:
        raise ValueError("Pairing overlap")
    for sentence, answers in per_sentence.items():
        expected = dict(zip(NEW_SKILLS, expected_pairing[sentence]))
        if answers != expected:
            raise ValueError("Inconsistent role oracle")


def protocol() -> dict:
    rows = dataset()
    p = {
        "version": VERSION,
        "source_checkpoint": SOURCE,
        "source_sha256": digest(Path(SOURCE)),
        "dataset": [{"sentence": r.sentence,"question":r.prompt,"role":r.skill,"answer":r.answer} for r in rows],
        "dataset_sha256": sha_json({"samples": [r.__dict__ for r in rows]}),
        "evaluation": "in_sample_training_only: all four greedy answers correct for all four sentences",
        "optimizer": "AdamW", "learning_rate": LR, "clip_norm": CLIP_NORM,
        "full_batch": True, "optimization_steps": STEPS, "eval_interval": EVAL_EVERY,
        "seed": SEED, "cpu_threads": 2,
        "mastery_threshold": {"complete_sentences_correct": EXPECTED_SENTENCES,
                              "consecutive_evaluations": 2},
        "early_stop": "stop after two consecutive full-mastery checks, or at budget",
        "no_rehearsal": True, "no_checkpoint_files": True,
        "no_validation_or_final_test": True,
        "not_a_promotion_or_generalization_measure": True,
        "limitations": ["Exact same examples used for training and measurement",
                        "One checkpoint and one tiny task corpus",
                        "No old-skill retention expected; diagnostic only"],
    }
    p["protocol_sha256"] = sha_json(p)
    return p


def verify_protocol(frozen: dict) -> None:
    if protocol() != frozen:
        raise ValueError("Protocol or source checkpoint changed since freeze")
    if sha_json({k: v for k, v in frozen.items() if k != "protocol_sha256"}) != frozen["protocol_sha256"]:
        raise ValueError("Protocol hash corrupted")


def measure(model, rows: list[QAExample], token: ByteTokenizer, batch: tuple) -> dict:
    x,y = batch
    was_training = model.training
    model.eval()
    try:
        with torch.inference_mode():
            logits, loss = model(x,y)
            mask=y!=-100
            correct=(logits.argmax(dim=-1)[mask] == y[mask]).sum().item()
            total=int(mask.sum().item())
        answers=batched_answers(model,[r.prompt for r in rows],token,limit=9,batch_size=16)
    finally:
        model.train(was_training)
    role_correct = {r:0 for r in NEW_SKILLS}
    sentence_answers = {}
    for row,predicted in zip(rows,answers):
        ok=predicted==row.answer
        role_correct[row.skill]+=int(ok)
        sentence_answers.setdefault(row.sentence,{})[row.skill]=ok
    complete=sum(all(v.values()) and len(v)==len(NEW_SKILLS) for v in sentence_answers.values())
    return {"answer_token_loss":round(float(loss.item()),7),
            "teacher_forced_byte_accuracy":round(correct/total,6),
            "teacher_forced_correct":int(correct), "teacher_forced_total":total,
            "greedy_role_correct":role_correct,
            "greedy_question_correct":sum(role_correct.values()),
            "greedy_question_total":len(rows),
            "complete_sentences_correct":complete,
            "complete_sentences_total":len(sentence_answers)}


def run(frozen: dict, output: Path) -> dict:
    if output.exists():
        raise FileExistsError(output)
    verify_protocol(frozen)
    torch.set_num_threads(2)
    random.seed(SEED)
    torch.manual_seed(SEED)
    tok=ByteTokenizer()
    rows=dataset()
    batch=qa_batch(rows,tok,'cpu')
    model=load_model(SOURCE,'cpu')
    if model.cfg.context_size < CONTEXT_REQUIRED:
        raise ValueError("Model context is shorter than frozen protocol")
    first=measure(model,rows,tok,batch)
    optimizer=torch.optim.AdamW(model.parameters(),lr=LR)
    history=[{"step":0,**first}]
    streak=0
    start=time.monotonic()
    for step in range(1,STEPS+1):
        model.train()
        _,loss=model(*batch)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),CLIP_NORM)
        optimizer.step()
        if step%EVAL_EVERY==0:
            metrics=measure(model,rows,tok,batch)
            history.append({"step":step,**metrics})
            streak=streak+1 if metrics["complete_sentences_correct"]==EXPECTED_SENTENCES else 0
            print(f"step={step} training_loss={metrics['answer_token_loss']:.4f} "
                  f"forced={metrics['teacher_forced_byte_accuracy']:.3f} "
                  f"greedy_questions={metrics['greedy_question_correct']}/{len(rows)} "
                  f"complete={metrics['complete_sentences_correct']}/{EXPECTED_SENTENCES}",flush=True)
            if streak>=2:
                break
    elapsed=round(time.monotonic()-start,3)
    if digest(Path(SOURCE)) != frozen["source_sha256"]:
        raise RuntimeError("Source research weights changed")
    last=history[-1]
    report={"version":VERSION,"protocol_sha256":frozen["protocol_sha256"],
            "source_sha256":frozen["source_sha256"],"status":"in-sample learnability only; no release",
            "elapsed_train_seconds":elapsed,"steps_ran":last["step"],
            "mastered":streak>=2,"history":history,
            "interpretation":"full fit shows only capacity to memorize this exact tiny task; "
               "failure to fit under budget is not proof of architectural incapacity",
            "independent_test_accessed":False,"checkpoint_saved":False}
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(report,indent=2)+"\n",encoding='utf-8')
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    p=parser.add_mutually_exclusive_group(required=True)
    p.add_argument('--freeze',type=Path)
    p.add_argument('--protocol',type=Path)
    parser.add_argument('--output',type=Path,default=Path('benchmarks/v0.17_tiny_learnability.json'))
    args=parser.parse_args()
    if args.freeze:
        if args.freeze.exists():raise FileExistsError(args.freeze)
        args.freeze.write_text(json.dumps(protocol(),indent=2)+"\n",encoding='utf-8')
        print('FROZEN',args.freeze,'SHA256',protocol()['protocol_sha256'])
    else:
        report=run(json.loads(args.protocol.read_text(encoding='utf-8')),args.output)
        print('FINAL',json.dumps({k:report[k] for k in ('elapsed_train_seconds','steps_ran','mastered')},sort_keys=True))

if __name__=='__main__':main()
