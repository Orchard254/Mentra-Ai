"""V0.4a: teacher-authored question paraphrases with independent regression checks.

The teacher lesson was created after discovering poor V0.3 paraphrase transfer.
No final test prompts or held-out source sentences enter training or model selection.
"""

import argparse
import copy
import json
from dataclasses import asdict
from pathlib import Path

import torch

from .evaluate import evaluate_bytes
from .model import MentraLM, ModelConfig
from .qa_data import QAExample, SKILLS, examples
from .teach import greedy_answer, qa_batch
from .tokenizer import ByteTokenizer
from .train import sample_batch

# These are TEACHING paraphrases, including the original prompt for rehearsal.
TEACHING_WORDINGS = {
    'who': ('Who? ', 'Who acted? ', 'Who is here? '),
    'action': ('Action? ', 'What happened? ', 'What was done? '),
}
# These are validation prompts for checkpoint selection, not training prompts.
VALIDATION_WORDINGS = {
    'who': ('Who acted? ',),
    'action': ('What happened? ',),
}
# These are final transfer challenges, never used for training or selection.
TRANSFER_WORDINGS = {
    'who': ('Name the person: ', 'Who did this? '),
    'action': ('Describe the deed: ', 'What did they do? '),
}


def with_wording(example: QAExample, wording: str) -> QAExample:
    return QAExample(f'{example.sentence}\n{wording}', example.answer,
                     example.skill, example.sentence)


def fit_example(example: QAExample, context: int) -> bool:
    return len((example.prompt + example.answer + '\n').encode('utf-8')) <= context + 1


def lessons(split: dict, context: int) -> dict:
    result = {skill: [] for skill in SKILLS}
    for skill in SKILLS:
        for example in split['train'][skill]:
            for wording in TEACHING_WORDINGS[skill]:
                candidate = with_wording(example, wording)
                if fit_example(candidate, context):
                    result[skill].append(candidate)
    if any(not items for items in result.values()):
        raise ValueError('No examples fit the model context')
    return result


def score(model: MentraLM, examples_for_split: dict, wordings: dict,
          tokenizer: ByteTokenizer, *, context: int) -> dict[str, dict[str, float]]:
    results = {}
    for skill in SKILLS:
        results[skill] = {}
        for wording in wordings[skill]:
            checks = [with_wording(e, wording) for e in examples_for_split[skill]]
            checks = [e for e in checks if fit_example(e, context)]
            if not checks:
                raise ValueError(f'No evaluation examples fit: {skill}, {wording}')
            correct = sum(greedy_answer(model, e.prompt, tokenizer) == e.answer for e in checks)
            results[skill][wording] = round(correct / len(checks), 5)
    return results


def run(args) -> dict:
    if min(args.steps, args.batch_size, args.eval_every, args.threads) < 1:
        raise ValueError('steps, batch size, eval interval and threads must be positive')
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    tokenizer = ByteTokenizer()
    ckpt = torch.load(args.init_from, map_location='cpu', weights_only=True)
    if ckpt.get('tokenizer') != 'utf8-bytes-v1':
        raise ValueError('Checkpoint tokenizer incompatible')
    model = MentraLM(ModelConfig(**ckpt['config'])).to(args.device)
    model.load_state_dict(ckpt['model'])
    split = examples(seed=args.dataset_seed)
    lesson_pool = lessons(split, model.cfg.context_size)
    val = split['val']
    old_wordings = {skill: (TEACHING_WORDINGS[skill][0],) for skill in SKILLS}
    replay = torch.tensor(tokenizer.encode(Path(args.replay).read_text()), dtype=torch.long)
    retention = torch.tensor(tokenizer.encode(Path(args.retention_val).read_text()), dtype=torch.long)
    old_retention = evaluate_bytes(model, retention, windows=32)['loss']
    initial_paraphrase = score(model, val, VALIDATION_WORDINGS, tokenizer, context=model.cfg.context_size)
    original_validation = score(model, val, old_wordings, tokenizer, context=model.cfg.context_size)
    best = copy.deepcopy(model.state_dict())
    best_step = 0
    best_paraphrase = initial_paraphrase
    best_original = original_validation
    best_average = sum(next(iter(s.values())) for s in initial_paraphrase.values()) / len(SKILLS)
    records = [{'step': 0, 'validation': initial_paraphrase, 'original_questions': original_validation,
                'language_loss': old_retention, 'selected': True}]
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    for step in range(1, args.steps + 1):
        # Teacher-set curriculum: 10% language replay, 20% old QA, 70% paraphrases.
        slot = (step - 1) % 10
        if slot == 9:
            x, y = sample_batch(replay, args.batch_size, model.cfg.context_size, args.device)
        else:
            selected_skill = SKILLS[(step - 1) % len(SKILLS)]
            pool = lesson_pool[selected_skill]
            if slot in (2, 6):
                pool = [e for e in pool if e.prompt.endswith(TEACHING_WORDINGS[selected_skill][0])]
            else:
                pool = [e for e in pool if not e.prompt.endswith(TEACHING_WORDINGS[selected_skill][0])]
            selection = torch.randint(0, len(pool), (args.batch_size,)).tolist()
            x, y = qa_batch([pool[i] for i in selection], tokenizer, args.device)
        model.train()
        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step % args.eval_every == 0 or step == args.steps:
            current_para = score(model, val, VALIDATION_WORDINGS, tokenizer, context=model.cfg.context_size)
            current_old = score(model, val, old_wordings, tokenizer, context=model.cfg.context_size)
            current_retention = evaluate_bytes(model, retention, windows=32)['loss']
            avg = sum(next(iter(s.values())) for s in current_para.values()) / len(SKILLS)
            # Avoid advancing at the cost of earlier question skills or language.
            eligible = (avg > best_average and
                        min(next(iter(s.values())) for s in current_old.values()) >= args.min_old_accuracy and
                        current_retention <= old_retention + args.max_retention_increase)
            records.append({'step': step, 'validation': current_para, 'original_questions': current_old,
                            'language_loss': current_retention, 'selected': eligible})
            print(f'step={step} paraphrase={current_para} old={current_old} '
                  f'language_loss={current_retention:.4f} selected={eligible}', flush=True)
            if eligible:
                best, best_step = copy.deepcopy(model.state_dict()), step
                best_paraphrase, best_original, best_average = current_para, current_old, avg
    model.load_state_dict(best)
    final_test = score(model, split['test'], TRANSFER_WORDINGS, tokenizer, context=model.cfg.context_size)
    old_test = score(model, split['test'], old_wordings, tokenizer, context=model.cfg.context_size)
    report = {'experiment': 'mentra-v0.4a-teacher-authored-paraphrase-training', 'seed': args.seed,
              'source': args.init_from, 'best_step': best_step,
              'initial_paraphrase_validation': initial_paraphrase,
              'best_paraphrase_validation': best_paraphrase,
              'best_original_validation': best_original,
              'final_unseen_question_wording_test': final_test,
              'final_original_question_test': old_test, 'log': records,
              'curriculum': {k:list(v) for k,v in TEACHING_WORDINGS.items()},
              'validation_wordings': {k:list(v) for k,v in VALIDATION_WORDINGS.items()},
              'transfer_wordings': {k:list(v) for k,v in TRANSFER_WORDINGS.items()},
              'limitations': ['Small shared-template corpus and only two skills',
                              'A manually authored teacher curriculum, not a live teacher LLM',
                              'Validation paraphrases were also teaching paraphrases: measures training generalization across sentence pairs, not across wordings',
                              'The final challenge uses novel question wordings but shared source grammar and vocabulary']}
    out = Path(args.output); out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'config': asdict(model.cfg), 'model': model.state_dict(), 'tokenizer':'utf8-bytes-v1',
                'source': args.init_from, 'best_step':best_step}, out)
    output = Path(args.report); output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print('selected_step=',best_step,'transfer_test=',final_test,'original_test=',old_test,flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--init-from', default='checkpoints/mentra-v0.3.pt')
    parser.add_argument('--replay', default='data/language_v0.2/train.txt')
    parser.add_argument('--retention-val', default='data/language_v0.2/val.txt')
    parser.add_argument('--output', default='checkpoints/mentra-v0.4a.pt')
    parser.add_argument('--report', default='reports/paraphrase_v0.4a.json')
    parser.add_argument('--steps', type=int, default=400)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--eval-every', type=int, default=100)
    parser.add_argument('--lr', type=float, default=0.0004)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--dataset-seed', type=int, default=1327)
    parser.add_argument('--seed', type=int, default=51)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--min-old-accuracy', type=float, default=0.8)
    parser.add_argument('--max-retention-increase', type=float, default=0.15)
    args = parser.parse_args()
    run(args)


if __name__ == '__main__':
    main()
