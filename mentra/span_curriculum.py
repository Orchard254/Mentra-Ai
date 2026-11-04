"""V0.6: teacher-guided extraction of previously unseen short actor/action spans.

Narrow synthetic English-like sentences, not general entity extraction.
Lexical strings are unique to each split; training sees no validation/test actors
or actions. A validation controller chooses the weakest skill and keeps old
copy/QA/language performance within configured regression limits.
"""

import argparse
import copy
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from .copy_curriculum import ALPHABET, make_splits as copy_splits, score_copy
from .evaluate import evaluate_bytes
from .model import MentraLM, ModelConfig
from .qa_data import SKILLS, examples as old_examples
from .teach import greedy_answer, per_skill_accuracy, qa_batch
from .tokenizer import ByteTokenizer
from .train import sample_batch


@dataclass(frozen=True)
class SpanExample:
    prompt: str
    answer: str
    skill: str
    sentence: str


def _unique_words(seed: int, n: int, copy_seed: int = 202605) -> list[str]:
    """Sample unique strings from known alphabet; no exact strings reused."""
    alphabet = ALPHABET
    all_words = [a + b + c for a in alphabet for b in alphabet for c in alphabet]
    all_words += [a + b + c + d for a in alphabet for b in alphabet
                  for c in alphabet for d in alphabet]
    # Prevent leakage from all V0.5 copy splits, including training strings.
    excluded = {e.text for split in copy_splits(copy_seed).values() for e in split}
    all_words = [w for w in all_words if w not in excluded]
    random.Random(seed).shuffle(all_words)
    if n > len(all_words):
        raise ValueError('requested too many unique words')
    return all_words[:n]


def make_span_splits(seed: int = 606, train_terms: int = 200,
                     val_terms: int = 45, test_terms: int = 45,
                     examples_per_skill: int = 80, copy_seed: int = 202605) -> dict:
    if min(train_terms, val_terms, test_terms, examples_per_skill) < 1:
        raise ValueError('split sizes must be positive')
    # Actor/action vocabulary and both split sets are entirely disjoint.
    total = 2 * (train_terms + val_terms + test_terms)
    words = _unique_words(seed, total, copy_seed)
    ranges = {}
    pos = 0
    for split, count in (('train', train_terms), ('val', val_terms), ('test', test_terms)):
        actors = words[pos:pos + count]
        actions = words[pos + count:pos + 2 * count]
        pos += 2 * count
        ranges[split] = (actors, actions)
    result = {}
    for i, (split, (actors, actions)) in enumerate(ranges.items()):
        rng = random.Random(seed + i + 100)
        tasks = {skill: [] for skill in SKILLS}
        count = examples_per_skill if split == 'train' else min(examples_per_skill, len(actors))
        for j in range(count):
            # Cycling through the split terms tests every word with enough examples.
            actor = actors[j % len(actors)]
            action = actions[(j * 17 + j // max(1, len(actions))) % len(actions)]
            if split == 'train':
                actor, action = rng.choice(actors), rng.choice(actions)
            sentence = f'{actor} did {action}.'
            for skill, question, target in (
                ('who', 'Who?', actor), ('action', 'Action?', action)
            ):
                prompt = f'{sentence}\n{question} '
                if len((prompt + target + '\n').encode('utf-8')) > 65:
                    raise AssertionError('example exceeds context window')
                tasks[skill].append(SpanExample(prompt, target, skill, sentence))
        result[split] = tasks
    for left in result:
        for right in result:
            if left >= right:
                continue
            a = {e.answer for skill in SKILLS for e in result[left][skill]}
            b = {e.answer for skill in SKILLS for e in result[right][skill]}
            assert a.isdisjoint(b)
    return result


def score_spans(model: MentraLM, rows: dict[str, list[SpanExample]],
                token: ByteTokenizer) -> dict[str, dict]:
    scores = {}
    for skill in SKILLS:
        correct = sum(greedy_answer(model, item.prompt, token, limit=8) == item.answer
                      for item in rows[skill])
        scores[skill] = {'correct': correct, 'total': len(rows[skill]),
                         'accuracy': round(correct / len(rows[skill]), 5)}
    return scores


def run(args) -> dict:
    if min(args.steps, args.eval_every, args.batch_size, args.threads) < 1:
        raise ValueError('steps, eval_every, batch_size and threads must be positive')
    if not 0 < args.lr <= 0.01:
        raise ValueError('invalid learning rate')
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    token = ByteTokenizer()
    checkpoints = torch.load(args.init_from, map_location='cpu', weights_only=True)
    if checkpoints.get('tokenizer') != 'utf8-bytes-v1':
        raise ValueError('unsupported tokenizer')
    model = MentraLM(ModelConfig(**checkpoints['config'])).to(args.device)
    model.load_state_dict(checkpoints['model'])
    if model.cfg.context_size < 64:
        raise ValueError('expected context of at least 64 bytes')
    spans = make_span_splits(args.dataset_seed, examples_per_skill=args.examples_per_skill, copy_seed=args.copy_seed)
    copy_rows = copy_splits(args.copy_seed)
    previous_qa = old_examples(args.qa_seed)
    replay = torch.tensor(token.encode(Path(args.replay).read_text(encoding='utf-8')), dtype=torch.long)
    heldout_language = torch.tensor(token.encode(Path(args.retention_val).read_text(encoding='utf-8')), dtype=torch.long)
    initial = score_spans(model, spans['val'], token)
    base_qa = per_skill_accuracy(model, previous_qa['val'], token)
    base_copy = score_copy(model, copy_rows['val'], token)
    base_language = evaluate_bytes(model, heldout_language, windows=24)['loss']
    best_score = sum(v['accuracy'] for v in initial.values()) / len(SKILLS)
    selected = copy.deepcopy(model.state_dict())
    best_step = 0
    logs = []
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    current = initial
    for step in range(1, args.steps + 1):
        model.train()
        slot = step % 10
        if slot == 0:
            x, y = sample_batch(replay, args.batch_size, model.cfg.context_size, args.device)
        elif slot in (3, 8):
            skill = SKILLS[(step // 10) % 2]
            pool = previous_qa['train'][skill]
            ix = torch.randint(0, len(pool), (args.batch_size,)).tolist()
            x, y = qa_batch([pool[i] for i in ix], token, args.device)
        elif slot == 5:
            pool = copy_rows['train']
            ix = torch.randint(0, len(pool), (args.batch_size,)).tolist()
            x, y = qa_batch([pool[i] for i in ix], token, args.device)
        else:
            # Teacher chooses weakest new extraction skill using validation ONLY.
            chosen = min(SKILLS, key=lambda s: (current[s]['accuracy'], SKILLS.index(s)))
            # Rotate some old/new spans to avoid complete specialization.
            if slot == 7:
                chosen = SKILLS[1 - SKILLS.index(chosen)]
            pool = spans['train'][chosen]
            ix = torch.randint(0, len(pool), (args.batch_size,)).tolist()
            x, y = qa_batch([pool[i] for i in ix], token, args.device)
        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step % args.eval_every == 0 or step == args.steps:
            current = score_spans(model, spans['val'], token)
            qa_val = per_skill_accuracy(model, previous_qa['val'], token)
            copy_val = score_copy(model, copy_rows['val'], token)
            lang_val = evaluate_bytes(model, heldout_language, windows=24)['loss']
            score = sum(v['accuracy'] for v in current.values()) / len(SKILLS)
            kept_qa = all(qa_val[s] >= base_qa[s] - args.qa_regression for s in SKILLS)
            kept_copy = copy_val['accuracy'] >= base_copy['accuracy'] - args.copy_regression
            kept_lang = lang_val <= base_language + args.max_language_loss_increase
            accepted = score > best_score and kept_qa and kept_copy and kept_lang
            logs.append({'step':step, 'spans_val': current, 'qa_val': qa_val,
                         'copy_val': copy_val['accuracy'], 'language_val_loss':lang_val,
                         'regression_gates':{'qa':kept_qa, 'copy':kept_copy, 'language':kept_lang},
                         'selected':accepted, 'train_batch_loss':round(loss.item(),5)})
            print(f'step={step} spans={ {s:current[s]["correct"] for s in SKILLS} } '
                  f'old_qa={qa_val} copy={copy_val["accuracy"]:.3f} lang={lang_val:.3f} '
                  f'accepted={accepted}',flush=True)
            if accepted:
                selected = copy.deepcopy(model.state_dict())
                best_score, best_step = score, step
    model.load_state_dict(selected)
    final = score_spans(model, spans['test'], token)  # untouched before selection
    final_qa = per_skill_accuracy(model, previous_qa['test'], token)
    final_copy = score_copy(model, copy_rows['test'], token)
    result = {'experiment':'mentra-v0.6-unseen-span-extraction',
              'initial_val':initial, 'selected_step':best_step, 'selected_val_score':best_score,
              'final_span_test':final, 'old_qa_test':final_qa, 'copy_test':final_copy,
              'base_qa_val':base_qa, 'base_copy_val':base_copy['accuracy'],
              'base_language_loss':base_language, 'log':logs,
              'seeds':{'train':args.seed, 'dataset':args.dataset_seed},
              'limits':['Same nine-letter alphabet across splits',
                        'Short synthetic sentence template with fixed Who?/Action? questions',
                        'Candidate lexemes exclude all saved V0.5 copy split strings; alphabet is familiar',
                        'One training run, no confidence intervals or matched-compute comparison',
                        'Independent test used only after checkpoint selection']}
    out=Path(args.output);out.parent.mkdir(parents=True,exist_ok=True)
    torch.save({'config':asdict(model.cfg),'model':model.state_dict(),
                'tokenizer':'utf8-bytes-v1','source':args.init_from,'selected_step':best_step},out)
    report=Path(args.report); report.parent.mkdir(parents=True,exist_ok=True)
    report.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print('selected',best_step,'final_test',final,'old_qa',final_qa,
          'copy',final_copy['exact'],'/',final_copy['total'],flush=True)
    return result


def main() -> None:
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--init-from',default='checkpoints/mentra-v0.5-copy.pt')
    p.add_argument('--replay',default='data/language_v0.2/train.txt')
    p.add_argument('--retention-val',default='data/language_v0.2/val.txt')
    p.add_argument('--output',default='checkpoints/mentra-v0.6-span.pt')
    p.add_argument('--report',default='reports/span_v0.6.json')
    p.add_argument('--steps',type=int,default=600)
    p.add_argument('--eval-every',type=int,default=150)
    p.add_argument('--batch-size',type=int,default=20)
    p.add_argument('--lr',type=float,default=0.00035)
    p.add_argument('--threads',type=int,default=2)
    p.add_argument('--seed',type=int,default=606)
    p.add_argument('--dataset-seed',type=int,default=606)
    p.add_argument('--examples-per-skill',type=int,default=120)
    p.add_argument('--copy-seed',type=int,default=202605)
    p.add_argument('--qa-seed',type=int,default=1327)
    p.add_argument('--qa-regression',type=float,default=0.1)
    p.add_argument('--copy-regression',type=float,default=0.1)
    p.add_argument('--max-language-loss-increase',type=float,default=0.15)
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    run(p.parse_args())


if __name__=='__main__':
    main()
