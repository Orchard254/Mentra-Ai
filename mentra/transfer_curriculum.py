"""V0.12 CPU study: held-out structural transfer under matched semantic training.

The restricted and diverse arms see identical pairs, swaps, role targets, update
counts, replay schedule and random initial state. The experimental treatment is
sentence format diversity, not access to final-test examples. This synthetic
research module does not promote any official checkpoint.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import itertools
import json
import random
import time
from dataclasses import asdict
from pathlib import Path

import torch

from .compositional_curriculum import load_model
from .contrastive_curriculum import fresh_vocab_10, retention, passes_retention
from .copy_curriculum import ALPHABET, make_splits as copy_splits
from .evaluate import evaluate_bytes
from .order_curriculum import NEW_SKILLS, QUESTIONS, TRAIN_FORMATS as V09_FORMS, _v08_retention_cases, _v08_rehearsal_cases, build_dataset as v09_dataset, fresh_vocab as v09_vocab, evaluate as order_evaluate
from .qa_data import QAExample, SKILLS as OLD_SKILLS, examples as old_examples
from .rehearsal_policy import rehearsal_skill, role_regression_failures
from .span_curriculum import _unique_words
from .structure_benchmark import FAMILIES as V11_FORMS, fresh_lexicons_11, flatten
from .syntax_curriculum import unique_lexicons
from .teach import qa_batch
from .tokenizer import ByteTokenizer
from .train import sample_batch
from .workflow import digest

VERSION = "mentra-v0.12-structural-transfer-v1"
SEEDS = (1212, 1213)
PILOT_SEED = 1210
# Deliberately short and visibly distinct formats. Only two actors/actions.
TRAIN_FORMATS = (
    "1={a1} {b1}; 2={a2} {b2}.",
    "<{a1}:{b1}>+<{a2}:{b2}>.",
    "A/{a1}/{b1}; B/{a2}/{b2}.",
    "{a1} {b1} | then | {a2} {b2}.",
    "Begin {a1}:{b1}; finish {a2}:{b2}.",
    "Top {a1} {b1}; low {a2} {b2}.",
    "[{a1}-{b1}] [{a2}-{b2}].",
    "I {a1} {b1} & II {a2} {b2}.",
)
VALIDATION = {
    "spatial": "Left {a1} {b1}; right {a2} {b2}.",
    "separator": "{a1}:{b1} ~ {a2}:{b2}.",
    "identifier": "Set1 {a1} {b1}; Set2 {a2} {b2}.",
    "sequence": "Ahead {a1} {b1}; behind {a2} {b2}.",
}
FINAL = {
    "spatial": "North {a1} {b1}; south {a2} {b2}.",
    "separator": "{a1}:{b1} // {a2}:{b2}.",
    "identifier": "Alpha {a1} {b1}; Beta {a2} {b2}.",
    "sequence": "Earlier {a1} {b1}; finally {a2} {b2}.",
}


def available_lexicons(seeds=SEEDS, train_terms=96, eval_terms=16):
    """Reserve all known earlier words, plus the new pilot and corrected runs."""
    if len(set(seeds)) != len(seeds) or not set(seeds).issubset({PILOT_SEED, *SEEDS}):
        raise ValueError("Unregistered or duplicate seed")
    if train_terms < 2 or eval_terms < 3:
        raise ValueError("Too few distinct terms for counterfactual pairs")
    reserved = {e.text for group in copy_splits().values() for e in group}
    reserved.update(_unique_words(606, 580, 202605))
    for part in unique_lexicons(707).values():
        reserved.update(part['actors'] + part['actions'])
    from .compositional_curriculum import fresh_lexicons
    for s in (808, 809):
        for part in fresh_lexicons(s).values():
            reserved.update(part['actors'] + part['actions'])
    for s in (909, 910, 911):
        for part in v09_vocab(s).values():
            reserved.update(part['actors'] + part['actions'])
    for s in (1010, 1011, 1012, 1013):
        for part in fresh_vocab_10(s).values():
            reserved.update(part['actors'] + part['actions'])
    for parts in fresh_lexicons_11().values():
        for part in parts.values():
            reserved.update(part['actors'] + part['actions'])
    pool = [''.join(p) for p in itertools.product(ALPHABET, repeat=5)]
    pool = [w for w in pool if w not in reserved]
    random.Random(120120).shuffle(pool)
    per_seed = 2 * (train_terms + 2 * eval_terms)
    if per_seed * 3 > len(pool):
        raise ValueError("Insufficient strictly new synthetic words")
    result = {}
    for i, seed in enumerate((PILOT_SEED, *SEEDS)):
        selected = pool[i * per_seed:(i + 1) * per_seed]
        parts = {}
        k = 0
        for stage, n in (("train", train_terms), ("val", eval_terms), ("test", eval_terms)):
            parts[stage] = {'actors': tuple(selected[k:k+n]),
                            'actions': tuple(selected[k+n:k+2*n])}
            k += 2*n
        result[seed] = parts
    return {seed: result[seed] for seed in seeds}


def check_formats():
    from .contrastive_curriculum import VALIDATION_FORMATS as V10_VAL, FINAL_FORMATS as V10_TEST
    from .order_curriculum import VALIDATION_FORMATS as V09_VAL, TEST_FORMATS as V09_TEST
    all_ours = list(TRAIN_FORMATS) + list(VALIDATION.values()) + list(FINAL.values())
    known = set(V09_FORMS) | set(V09_VAL) | set(V09_TEST) | set(V10_VAL) | set(V10_TEST)
    known.update(f for forms in V11_FORMS.values() for f in forms.values())
    if len(set(all_ours)) != len(all_ours) or set(all_ours) & known:
        raise AssertionError("Exact structural format collision")
    if set(VALIDATION) != set(FINAL):
        raise AssertionError("Imbalanced format families")
    for fmt in all_ours:
        if any(fmt.count('{' + k + '}') != 1 for k in ('a1', 'b1', 'a2', 'b2')):
            raise AssertionError("Each role must occur once per sentence")


def make_pairs(words, *, seed, stage, train_pairs):
    rng = random.Random(seed + {"train": 1, "val": 2, "test": 3}[stage])
    a, b = words['actors'], words['actions']
    if stage == 'train':
        pairs = [tuple(rng.sample(a, 2) + rng.sample(b, 2)) for _ in range(train_pairs)]
    else:
        a, b = list(a), list(b)
        rng.shuffle(a); rng.shuffle(b)
        pairs = [(a[i], a[(i+1) % len(a)], b[i], b[(i+1) % len(b)]) for i in range(len(a))]
    return pairs


def qa_samples(form: str, a1: str, a2: str, b1: str, b2: str):
    sentence = form.format(a1=a1, a2=a2, b1=b1, b2=b2)
    answers = {'first_who': a1, 'last_who': a2, 'first_action': b1, 'last_action': b2}
    samples = {}
    for skill in NEW_SKILLS:
        e = QAExample(sentence+'\n'+QUESTIONS[skill], answers[skill], skill, sentence)
        if len((e.prompt + e.answer + '\n').encode('utf-8')) > 65:
            raise ValueError(f'64-context budget exceeded: {sentence}')
        samples[skill] = e
    return samples


def family_cases(parts, seed, stage, train_pairs=160):
    if stage not in ('val', 'test'):
        raise ValueError('Only held-out stages allowed')
    forms = VALIDATION if stage == 'val' else FINAL
    result = {family: {s: [] for s in NEW_SKILLS} for family in forms}
    for a1, a2, b1, b2 in make_pairs(parts[stage], seed=seed, stage=stage, train_pairs=train_pairs):
        for values in ((a1,a2,b1,b2),(a2,a1,b2,b1)):
            for family, form in forms.items():
                samples = qa_samples(form, *values)
                for skill, example in samples.items():
                    result[family][skill].append(example)
    return result


def score_families(model, cases, token):
    families = {name: order_evaluate(model, examples, token) for name, examples in cases.items()}
    return {'families': families, 'aggregate': flatten(families)}


def rank(score):
    ag = score['aggregate']
    return (ag['worst_family_complete'], ag['complete_sentences']['accuracy'],
            min(s['accuracy'] for s in ag['roles'].values()))


def protocol():
    check_formats()
    lex = available_lexicons((PILOT_SEED, *SEEDS))
    out = {'version': VERSION, 'seeds': list(SEEDS), 'pilot_seed': PILOT_SEED,
           'source_checkpoints': {
               '1212':'checkpoints/seed1012/mentra-v0.10-contrastive.pt',
               '1213':'checkpoints/seed1013/mentra-v0.10-contrastive.pt'},
           'train_formats':list(TRAIN_FORMATS), 'validation_families':VALIDATION,
           'final_families':FINAL, 'train_terms':96,'eval_terms':16,'train_pairs':160,'lexical_length':5,
           'training_updates':400, 'batch_size':16, 'learning_rate':0.00012,
           'early_validation_steps':[100,200,300,400],
           'curriculum':'60% new, 10% previous-order, 10% grammar, 10% QA, 5% copy, 5% language',
           'selection':'worst held-out validation family four-of-four, then overall, then weakest individual role; retention gate',
           'final_test':'once only after selecting both arms, do not train on final formats or words',
           'decision_thresholds':{'min_family_complete':0.25,'overall_complete':0.5,'weakest_role':0.6},
           'lexicon_sha256':{str(seed):{stage: hashlib.sha256('\n'.join(words['actors']+words['actions']).encode()).hexdigest()
                            for stage,words in parts.items()} for seed,parts in lex.items()},
           'status':'prepared before training and final evaluation; not a promotion contract'}
    out['protocol_sha256']=hashlib.sha256(json.dumps(out,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    return out


def verify_protocol(frozen):
    expected=protocol()
    if frozen != expected:
        raise ValueError('Frozen protocol contents differ; no evaluation permitted')


def samples_for_step(rng, words, pairs, step, mode):
    if mode not in ('restricted','diverse'):
        raise ValueError(mode)
    specs=[]
    for i in range(16):
        a1,a2,b1,b2 = pairs[rng.randrange(len(pairs))]
        if rng.randrange(2):
            a1,a2,b1,b2=a2,a1,b2,b1
        drawn_form_idx=rng.randrange(len(TRAIN_FORMATS))
        form_idx=drawn_form_idx if mode=='diverse' else 0
        skill=NEW_SKILLS[(step+i)%4]
        specs.append(qa_samples(TRAIN_FORMATS[form_idx],a1,a2,b1,b2)[skill])
    return specs



def normalized_role_scores(retention_metrics):
    """Flatten all old QA, grammar, and order roles for strict regression gates."""
    r=retention_metrics
    return {'qa_who':r['old_qa']['who'], 'qa_action':r['old_qa']['action'],
            'grammar_who':r['grammar']['who']['accuracy'],
            'grammar_action':r['grammar']['action']['accuracy'],
            'order_first_who':r['old_order']['first_who']['accuracy'],
            'order_last_who':r['old_order']['last_who']['accuracy'],
            'order_first_action':r['old_order']['first_action']['accuracy'],
            'order_last_action':r['old_order']['last_action']['accuracy']}

def train_arm(args, mode, pairs, train_words, val_cases, replay_data, replay_policy="legacy", *,
              sample_fn=None, strict_roles=False):
    torch.manual_seed(args.seed)
    rng=random.Random(args.seed+83)
    token=ByteTokenizer()
    model=load_model(args.init_from,'cpu')
    opt=torch.optim.AdamW(model.parameters(),lr=args.lr)
    qa,copies,grammar_train,grammar_val,prior_order,replay,language_val=replay_data
    initial_ret=retention(model, token, qa, copies, grammar_val, prior_order['val'], language_val)
    starting=score_families(model,val_cases,token)
    best_rank=rank(starting); best_step=0
    best_state=copy.deepcopy(model.state_dict())
    best_ret=initial_ret; best_val=starting
    history=[]
    start=time.monotonic()
    for step in range(1,args.steps+1):
        slot=(step-1)%20
        if slot==19:
            x,y=sample_batch(replay,args.batch_size,model.cfg.context_size,'cpu')
        elif slot==18:
            pool=copies['train'];idx=torch.randint(0,len(pool),(args.batch_size,)).tolist()
            x,y=qa_batch([pool[i] for i in idx],token,'cpu')
        elif slot in (16,17):
            skill=rehearsal_skill("v0.12",step,"old_qa",replay_policy);pool=qa['train'][skill]
            idx=torch.randint(0,len(pool),(args.batch_size,)).tolist()
            x,y=qa_batch([pool[i] for i in idx],token,'cpu')
        elif slot in (14,15):
            skill=rehearsal_skill("v0.12",step,"grammar",replay_policy);pool=grammar_train[skill]
            idx=torch.randint(0,len(pool),(args.batch_size,)).tolist()
            x,y=qa_batch([pool[i] for i in idx],token,'cpu')
        elif slot in (12,13):
            skill=rehearsal_skill("v0.12",step,"prior_order",replay_policy);pool=prior_order['train'][skill]
            idx=torch.randint(0,len(pool),(args.batch_size,)).tolist()
            x,y=qa_batch([pool[i] for i in idx],token,'cpu')
        else:
            batch=(sample_fn or samples_for_step)(rng,train_words,pairs,step,mode)
            x,y=qa_batch(batch,token,'cpu')
        model.train();_,loss=model(x,y)
        opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
        opt.step()
        if step%args.eval_every==0 or step==args.steps:
            v=score_families(model,val_cases,token)
            r=retention(model,token,qa,copies,grammar_val,prior_order['val'],language_val)
            # The legacy V0.12 path retains historical aggregate-only behavior.
            # V0.14's opt-in gate also protects every prior role independently.
            role_failures = role_regression_failures(
                normalized_role_scores(initial_ret), normalized_role_scores(r)) if strict_roles else {}
            eligible=passes_retention(r,initial_ret,args) and not role_failures
            selected=eligible and rank(v)>best_rank
            if selected:
                best_rank=rank(v);best_step=step;best_state=copy.deepcopy(model.state_dict())
                best_val=v;best_ret=r
            info={'step':step,'new_validation':v['aggregate'], 'retention_pass':eligible,
                  'selected':selected,'retention':r,'role_regression_failures':role_failures,
                  'training_loss':round(loss.item(),5)}
            history.append(info)
            print(mode,'step',step,'val worst',round(rank(v)[0],4),'all4',v['aggregate']['complete_sentences']['correct'],
                  'min-role',round(rank(v)[2],3),'retain',eligible,'selected',selected,flush=True)
    model.load_state_dict(best_state)
    return model,{'mode':mode,'starting_validation':starting,'starting_retention':initial_ret,
                  'best_step':best_step,'selected_validation':best_val,'selected_retention':best_ret,
                  'history':history,'training_seconds':round(time.monotonic()-start,3)}


def run(args):
    if args.seed not in (PILOT_SEED,*SEEDS): raise ValueError('Unregistered seed')
    if args.steps<1 or args.eval_every<1 or args.batch_size!=16: raise ValueError('Invalid run size')
    if args.steps>400 or args.lr>0.0002 or args.lr<=0:raise ValueError('Outside bounded experiment')
    if args.seed!=PILOT_SEED and (args.steps!=400 or args.eval_every!=100 or abs(args.lr-0.00012)>1e-10):
        raise ValueError('Corrected run must use frozen optimization schedule')
    if args.seed==PILOT_SEED and not args.pilot:
        raise ValueError('Pilot must not look at independent final data')
    verify_protocol(json.loads(Path(args.protocol).read_text()))
    if Path(args.report).exists():raise FileExistsError(args.report)
    if not args.pilot and Path(args.output_dir).exists() and any(Path(args.output_dir).iterdir()):
        raise FileExistsError('Refusing to overwrite previous output directory')
    torch.set_num_threads(args.threads)
    source_hash=digest(Path(args.init_from))
    lex=available_lexicons((args.seed,),train_terms=96,eval_terms=16)[args.seed]
    pairs=make_pairs(lex['train'],seed=args.seed,stage='train',train_pairs=160)
    val_cases=family_cases(lex,args.seed,'val')
    qa=old_examples(1327);copies=copy_splits(202605)
    grammar_seed=808 if args.seed in (PILOT_SEED,1212) else 809
    prev_seed=910 if args.seed in (PILOT_SEED,1212) else 911
    grammar_train=_v08_rehearsal_cases(grammar_seed)
    grammar_val=_v08_retention_cases(grammar_seed)
    old_order,_=v09_dataset(prev_seed)
    token=ByteTokenizer()
    replay=torch.tensor(token.encode(Path('data/language_v0.2/train.txt').read_text()),dtype=torch.long)
    lang_val=torch.tensor(token.encode(Path('data/language_v0.2/val.txt').read_text()),dtype=torch.long)
    replay_data=(qa,copies,grammar_train,grammar_val,old_order,replay,lang_val)
    models={};arms={};start=time.monotonic()
    for mode in ('restricted','diverse'):
        models[mode],arms[mode]=train_arm(args,mode,pairs,lex['train'],val_cases,replay_data)
    report={'version':VERSION,'seed':args.seed,'pilot':args.pilot,'source':args.init_from,
            'source_sha256':source_hash,'frozen_protocol_sha256':protocol()['protocol_sha256'],
            'shared_training_pairs':len(pairs),'arms':arms,'training_steps_per_arm':args.steps}
    if not args.pilot:
        # Evaluator is invoked once, only after both arms' weights are locked.
        test_cases=family_cases(lex,args.seed,'test')
        for mode in ('restricted','diverse'):
            arms[mode]['final_test']=score_families(models[mode],test_cases,token)
            arms[mode]['old_qa_final']={k:round(v,5) for k,v in __import__('mentra.teach',fromlist=['per_skill_accuracy']).per_skill_accuracy(models[mode],qa['test'],token).items()}
        # Save only newly selected checkpoints; do not repackage unchanged sources.
        Path(args.output_dir).mkdir(parents=True,exist_ok=True)
        for mode in ('restricted','diverse'):
            if arms[mode]['best_step']>0:
                dest=Path(args.output_dir)/f'mentra-v0.12-{mode}.pt'
                torch.save({'config':asdict(models[mode].cfg),'model':models[mode].state_dict(),
                            'tokenizer':'utf8-bytes-v1','source_sha256':source_hash,
                            'best_step':arms[mode]['best_step'],'mode':mode},dest)
                arms[mode]['checkpoint']=str(dest)
                arms[mode]['checkpoint_sha256']=digest(dest)
        report['decision']='Research only; must pass worst-family and old-skill thresholds before promotion'
    else:
        report['decision']='Exploratory pilot; final test not evaluated, no checkpoint saved'
    report['wall_seconds']=round(time.monotonic()-start,3)
    Path(args.report).parent.mkdir(parents=True,exist_ok=True)
    Path(args.report).write_text(json.dumps(report,indent=2)+'\n')
    if digest(Path(args.init_from))!=source_hash:raise RuntimeError('Source changed during experiment')
    print('REPORT',args.report,'elapsed',report['wall_seconds'],'seconds',flush=True)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed',type=int,default=1212)
    p.add_argument('--init-from',default='checkpoints/seed1012/mentra-v0.10-contrastive.pt')
    p.add_argument('--protocol',default='BENCHMARK_V0.12_PROTOCOL.json')
    p.add_argument('--output-dir',default='checkpoints/seed1212')
    p.add_argument('--report',default='reports/transfer_v0.12_seed1212.json')
    p.add_argument('--steps',type=int,default=400)
    p.add_argument('--eval-every',type=int,default=100)
    p.add_argument('--batch-size',type=int,default=16)
    p.add_argument('--lr',type=float,default=0.00012)
    p.add_argument('--threads',type=int,default=2)
    p.add_argument('--pilot',action='store_true')
    p.add_argument('--qa-regression',type=float,default=0.1)
    p.add_argument('--copy-regression',type=float,default=0.1)
    p.add_argument('--grammar-regression',type=float,default=0.2)
    p.add_argument('--order-regression',type=float,default=0.15)
    p.add_argument('--language-regression',type=float,default=0.15)
    args=p.parse_args()
    run(args)

if __name__=='__main__':main()
