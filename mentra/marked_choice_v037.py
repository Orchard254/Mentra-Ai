"""V0.37: advance qualified V0.36 research weights one prerequisite at a time.

Learn to reproduce the *marked* word among two unmarked four-byte distractors;
the marker is either [] or (), and marked position is first, middle or last.
Neither participants nor semantic agents are being learned here. Source weights
are the two separately qualified V0.36 branches, NOT the official model.

All source hashes, splits, schedules, tests and thresholds are frozen before
training. Independent final words are locked until BOTH source branches pass
validation + historical and fresh-copy retention. No promotion otherwise.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import itertools
import json
import random
from functools import lru_cache
from pathlib import Path

import torch

from .actor_from_copy_v034 import words as v034_words
from .compositional_curriculum import load_model
from .copy_curriculum import ALPHABET, make_splits as old_copy_splits
from .delimiter_copy_v036 import examples as prior_delimiter_cases, names as v036_names
from .evaluate import evaluate_bytes
from .marked_span_v035 import splits as v035_splits
from .qa_data import QAExample, examples as old_qa
from .span_curriculum import _unique_words
from .syntax_curriculum import batched_answers, unique_lexicons
from .teach import qa_batch
from .tokenizer import ByteTokenizer

VERSION = 'mentra-v0.37-marked-three-token-choice-v1'
SOURCE = {
    '3601': ('checkpoints/v036/mentra-v0.36-delimited-seed3601.pt',
             '2cd011de188e1abdd1cc0409149292e8c70a7e35bbd82c7259b1586b4b890ee3'),
    '3602': ('checkpoints/v036/mentra-v0.36-delimited-seed3602.pt',
             'b32d9c373748ce5044a764ed11426a1c197f5aaf3fe8a9d6aa0c96e75e439b6f'),
}
# Both source lineages descend from one historical V0.5 checkpoint.
SEEDS = {'3601': 3701, '3602': 3702}
DATA_SEED = 370037
COUNT = {'train': 200, 'validation': 24, 'sealed_final': 24}
WRAPPERS = ('[{name}]', '({name})')
POSITIONS = ('first', 'middle', 'last')
STEPS, CHECKS, BATCH, LR = 640, (160, 320, 480, 640), 16, 0.0003
MIN_VALIDATION_PER_CELL = 22   # 22/24; require every wrapper AND position
MIN_FINAL_PER_CELL = 22        # Predeclared; no tuning on independent final


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def sha(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


@lru_cache(maxsize=1)
def split_triples():
    reserved = {item.text for section in old_copy_splits(202605).values() for item in section}
    reserved.update(_unique_words(606, 580))
    for section in unique_lexicons(707).values():
        reserved.update(section['actors'])
        reserved.update(section['actions'])
    for section in v034_words().values():
        reserved.update(section)
    for section in v035_splits().values():
        reserved.update(word for triple in section for word in triple)
    for section in v036_names().values():
        reserved.update(section)
    available = [''.join(chars) for chars in itertools.product(ALPHABET, repeat=4)
                 if ''.join(chars) not in reserved]
    random.Random(DATA_SEED).shuffle(available)
    needed = sum(COUNT.values()) * 3
    assert needed <= len(available), (needed, len(available))
    out = {}
    start = 0
    for label, n in COUNT.items():
        out[label] = tuple(tuple(available[i:i+3]) for i in range(start, start+n*3, 3))
        start += n*3
    return out


def cases(split, *, open_final=False):
    if split == 'sealed_final' and not open_final:
        raise PermissionError('Fresh final is not accessible before mastery+retention gate')
    if split not in COUNT:
        raise ValueError(split)
    groups = {}
    for index, wrapper in enumerate(WRAPPERS):
        for position, slot in enumerate(POSITIONS):
            rows = []
            for triple in split_triples()[split]:
                words = list(triple)
                target = words[position]
                words[position] = wrapper.format(name=target)
                phrase = ' '.join(words)
                prompt = 'Copy: ' + phrase + '\nAnswer: '
                row = QAExample(prompt, target, 'marked_choice', phrase)
                assert len((prompt + target + '\n').encode()) <= 65
                rows.append(row)
            groups[f'{"square" if index == 0 else "round"}_{slot}'] = rows
    return groups


def old_delimiter(split):
    return prior_delimiter_cases(split, 'delimited')


def fresh_delimiter():
    # Validation-word delimiter copying is independent of the three-token task.
    # These validation words have never appeared in training for V0.37 or V0.36.
    fresh = [triple[1] for triple in split_triples()['validation']]
    return {('square' if n == 0 else 'round'): [
        QAExample('Copy: ' + wrap.format(name=w) + '\nAnswer: ', w,
                  'delimiter_copy', wrap.format(name=w)) for w in fresh]
        for n, wrap in enumerate(WRAPPERS)}


def schedule(seed):
    rng = random.Random(seed + DATA_SEED)
    schedule_rows = []
    for i in range(STEPS):
        slot = i % 12
        task = ('new' if slot < 7 else 'old_delimiter' if slot < 9 else
                'old_copy' if slot == 9 else 'old_qa' if slot == 10 else 'language')
        skill = None
        if task == 'old_qa':
            skill = 'who' if (i // 12) % 2 == 0 else 'action'
        pool_size = {'new': len(WRAPPERS)*len(POSITIONS)*COUNT['train'],
                     'old_delimiter': len(WRAPPERS)*320,
                     'old_copy': 1500, 'old_qa': 72,
                     'language': len(Path('data/language_v0.2/train.txt').read_bytes())-65}[task]
        schedule_rows.append({'task': task, 'skill': skill,
                              'indices': [rng.randrange(pool_size) for _ in range(BATCH)]})
    return schedule_rows


def integrity():
    pools = split_triples()
    assert tuple(len(pools[k]) for k in COUNT) == tuple(COUNT.values())
    assert len(set(w for triples in pools.values() for t in triples for w in t)) == sum(COUNT.values())*3
    assert all(len(w) == 4 and set(w) <= set(ALPHABET)
               for triples in pools.values() for t in triples for w in t)
    assert {w for tri in pools['train'] for w in tri}.isdisjoint(
        {w for tri in pools['validation'] for w in tri})
    for s in ('train','validation'):
        groups = cases(s)
        assert len(groups) == 6 and all(len(v) == COUNT[s] for v in groups.values())
        for cell, rows in groups.items():
            assert all(('[' + r.answer + ']' in r.sentence) if cell.startswith('square')
                       else ('(' + r.answer + ')' in r.sentence) for r in rows)
            assert all(r.answer not in ' '.join(r.sentence.split(' ')[i]
                           for i in range(3) if (i != POSITIONS.index(cell.split('_')[1])))
                       for r in rows)
    assert len(fresh_delimiter()['square']) == COUNT['validation']
    try:
        cases('sealed_final')
    except PermissionError:
        pass
    else:
        raise AssertionError('Final must be locked')
    for key, seed in SEEDS.items():
        plan = schedule(seed)
        assert len(plan) == STEPS and key in SOURCE
        assert sum(x['task'] == 'new' for x in plan) > 350
        assert sum(x['task'] == 'old_delimiter' for x in plan) > 100
    return True


def protocol():
    integrity()
    result = {
        'version': VERSION, 'code_sha256': digest(__file__),
        'source_checkpoints': {k:{'file':v[0],'sha256':v[1],'train_seed':SEEDS[k]}
                               for k,v in SOURCE.items()},
        'related_code_sha256': {
            p: digest(p) for p in ('mentra/delimiter_copy_v036.py',
                                    'mentra/marked_span_v035.py','mentra/qa_data.py',
                                    'mentra/copy_curriculum.py','mentra/teach.py',
                                    'mentra/syntax_curriculum.py')},
        'data_seed': DATA_SEED,'alphabet':ALPHABET,'count_triples': COUNT,
        'split_hashes': {k:sha(v) for k,v in split_triples().items()},
        'schedule_hashes': {key:sha(schedule(seed)) for key,seed in SEEDS.items()},
        'wrappers': list(WRAPPERS), 'positions': list(POSITIONS),
        'steps': STEPS, 'checkpoints': list(CHECKS), 'batch_size': BATCH,
        'optimizer':'AdamW', 'learning_rate':LR, 'cpu_threads':2,'clip_grad_norm':1.0,
        'training_mix':'7 new, 2 historical delimiter, 1 plain copy, 1 old QA, 1 language per 12 updates',
        'selection_gate':{
            'new_each_wrapper_position_correct_of_24':MIN_VALIDATION_PER_CELL,
            'historical_delimiter_min_correct_of64':'max(56, source_baseline-4) each',
            'fresh_delimiter_min_correct_of24':'max(20, source_baseline-3) each',
            'historical_who_min_correct_of12':10,
            'historical_action_min_correct_of12':10,
            'historical_copy_min_correct_of24':21,
            'language_loss_max_increase':0.15,
            'both_source_lineages_must_qualify':True,
        },
        'final_gate':{'new_each_wrapper_position_correct_of24':MIN_FINAL_PER_CELL,
                      'both_source_lineages_must_pass':True},
        'final_lock':'Final words are never materialized as questions unless both lineages independently pass the selection gate; score once; do not retrain on exposed final.',
        'scope':['Only 4-letter words from abcdefghi and same Copy:/Answer: prompt; explicit [] and () markers.',
                 'Two distractor words; no unmarked entity selection, semantic roles or novel delimiter types.',
                 'Each lineage descends from same V0.5 base; not independent initializations.',
                 'Prior-copy/QA retention uses previously exposed sets; fresh delimiter retention is new validation, not final.',
                 'Best checkpoint is selected by validation then independently checked once on final.'],
        'no_official_release_change':True,
        'checkpoint_policy':'Save only if both source lineages pass independent final and retention gate',
    }
    result['protocol_sha256']=sha(result)
    return result


def verify(p):
    if sha(p) != sha(protocol()):
        raise ValueError('Frozen protocol, code, dependencies, splits or schedules mismatch')
    if p['protocol_sha256'] != sha({k:v for k,v in p.items() if k!='protocol_sha256'}):
        raise ValueError('Frozen protocol self-hash invalid')
    for filename, expected in SOURCE.values():
        if digest(filename) != expected:
            raise ValueError('Source checkpoint integrity failure: '+filename)


def score(model, rows, tok, limit=9, sample_errors=0):
    out={}
    for label, items in rows.items():
        predictions=batched_answers(model,[x.prompt for x in items],tok,limit=limit,batch_size=32)
        bad=[{'prompt':r.prompt,'expected':r.answer,'generated':g}
             for g,r in zip(predictions,items) if g!=r.answer]
        out[label]={'correct':len(items)-len(bad),'total':len(items)}
        if sample_errors:
            out[label]['errors']=bad[:sample_errors]
    return out


def retention(model,tok,oldqa,oldcopy,lang,history_delim,fresh_delim):
    return {
        'who':score(model,{'who':oldqa['val']['who']},tok,limit=28)['who'],
        'action':score(model,{'action':oldqa['val']['action']},tok,limit=28)['action'],
        'copy':score(model,{'copy':oldcopy['val'][:24]},tok,limit=10)['copy'],
        'historical_delimiter':score(model,history_delim,tok),
        'fresh_delimiter':score(model,fresh_delim,tok),
        'language':evaluate_bytes(model,lang,windows=16),
    }


def qualifies(validation,old,baseline):
    return (
        len(validation)==6 and all(v['correct']>=MIN_VALIDATION_PER_CELL for v in validation.values())
        and old['who']['correct']>=10 and old['action']['correct']>=10
        and old['copy']['correct']>=21
        and all(old['historical_delimiter'][k]['correct']>=max(56,baseline['historical_delimiter'][k]['correct']-4)
                for k in old['historical_delimiter'])
        and all(old['fresh_delimiter'][k]['correct']>=max(20,baseline['fresh_delimiter'][k]['correct']-3)
                for k in old['fresh_delimiter'])
        and old['language']['loss']<=baseline['language']['loss']+0.15
    )


def train(frozen, output,qualified_dir):
    output=Path(output)
    if output.exists():raise FileExistsError('Do not overwrite an experiment')
    verify(frozen)
    torch.set_num_threads(2)
    tok=ByteTokenizer()
    newtrain=[r for rows in cases('train').values() for r in rows]
    newval=cases('validation')
    histdelim=[r for rows in old_delimiter('train').values() for r in rows]
    histval=old_delimiter('validation')
    freshval=fresh_delimiter()
    copies=old_copy_splits(202605)
    qa=old_qa(1327)
    lt=torch.tensor(tok.encode(Path('data/language_v0.2/train.txt').read_text()),dtype=torch.long)
    lv=torch.tensor(tok.encode(Path('data/language_v0.2/val.txt').read_text()),dtype=torch.long)
    baseline={}
    results={}
    selected={}
    for key,(source,source_sha) in SOURCE.items():
        seed=SEEDS[key]
        random.seed(seed)
        torch.manual_seed(seed)
        model=load_model(source,'cpu')
        base=retention(model,tok,qa,copies,lv,histval,freshval)
        baseline[key]={'new_pattern':score(model,newval,tok,sample_errors=2),'retention':base}
        opt=torch.optim.AdamW(model.parameters(),lr=LR)
        hist=[]
        for step, batch in enumerate(schedule(seed),1):
            if batch['task']=='language':
                x=torch.stack([lt[i:i+64] for i in batch['indices']])
                y=torch.stack([lt[i+1:i+65] for i in batch['indices']])
            else:
                source_rows={'new':newtrain,'old_delimiter':histdelim,'old_copy':copies['train'],
                             'old_qa':qa['train'][batch['skill']] if batch['skill'] else []}
                pool=source_rows[batch['task']]
                x,y=qa_batch([pool[i] for i in batch['indices']],tok,'cpu')
            model.train()
            _,loss=model(x,y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
            opt.step()
            if step in CHECKS:
                val=score(model,newval,tok,sample_errors=2)
                old=retention(model,tok,qa,copies,lv,histval,freshval)
                passed=qualifies(val,old,base)
                hist.append({'step':step,'new':val,'retention':old,
                             'passes_gate':passed,'last_loss':round(float(loss.item()),6)})
                if passed and key not in selected:
                    selected[key]=(step,copy.deepcopy(model.state_dict()))
                print('V0.37',key,step,
                      {k:v['correct'] for k,v in val.items()},
                      'retained',old['who']['correct'],old['action']['correct'],
                      'pass',passed,flush=True)
        results[key]=hist
    eligible=len(selected)==len(SOURCE)
    final=None
    output_files=[]
    if eligible:
        # No final question is materialized before every lineage passes selection.
        final_cases=cases('sealed_final',open_final=True)
        final={}
        for key in SOURCE:
            best_step,state=selected[key]
            m=load_model(SOURCE[key][0],'cpu')
            m.load_state_dict(state)
            final[key]={'selected_step':best_step,'scores':score(m,final_cases,tok)}
        if all(all(row['correct']>=MIN_FINAL_PER_CELL for row in final[key]['scores'].values())
               for key in SOURCE):
            dest=Path(qualified_dir);dest.mkdir(parents=True,exist_ok=True)
            for key in SOURCE:
                source=SOURCE[key][0]
                payload=copy.deepcopy(torch.load(source,map_location='cpu',weights_only=True))
                payload['model']=selected[key][1]
                payload['source']=source
                payload['research_pattern']='v037-marked-choice'
                payload['selected_step']=selected[key][0]
                pathname=dest/f'mentra-v0.37-marked-choice-from-{key}.pt'
                if pathname.exists():raise FileExistsError('Refuse overwrite qualified binary')
                torch.save(payload,pathname)
                output_files.append({'lineage':key,'path':str(pathname),'sha256':digest(pathname)})
    if any(digest(src)!=checksum for src,checksum in SOURCE.values()):
        raise RuntimeError('Source file mutated')
    summary={'version':VERSION,'protocol_sha256':frozen['protocol_sha256'],
             'source_sha256':{k:digest(v[0]) for k,v in SOURCE.items()},
             'baseline':baseline,'runs':results,'all_validation_and_retention_passed':eligible,
             'independent_final_scored':eligible,'independent_final':final,
             'qualified_research_checkpoints':output_files,'official_v03_unchanged':True}
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(summary,indent=2)+'\n')
    return summary


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    control=ap.add_mutually_exclusive_group(required=True)
    control.add_argument('--validate',action='store_true')
    control.add_argument('--freeze',type=Path)
    control.add_argument('--protocol',type=Path)
    ap.add_argument('--output',type=Path,default=Path('benchmarks/v0.37_results.json'))
    ap.add_argument('--qualified-dir',type=Path,default=Path('checkpoints/v037'))
    args=ap.parse_args()
    if args.validate:
        assert integrity()
        assert not qualifies({k:{'correct':21} for k in cases('validation')},
                             {'who':{'correct':12},'action':{'correct':12},'copy':{'correct':24},
                              'historical_delimiter':{'wrapper1':{'correct':64},'wrapper2':{'correct':64}},
                              'fresh_delimiter':{'square':{'correct':24},'round':{'correct':24}},
                              'language':{'loss':0.2}},
                             {'historical_delimiter':{'wrapper1':{'correct':64},'wrapper2':{'correct':64}},
                              'fresh_delimiter':{'square':{'correct':24},'round':{'correct':24}},
                              'language':{'loss':0.2}})
        assert sha(protocol())==sha(json.loads(json.dumps(protocol())))
        print('V0.37 integrity and gating checks passed')
    elif args.freeze:
        path=args.freeze
        if path.exists():raise FileExistsError(path)
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps(protocol(),indent=2)+'\n')
        print('FROZEN',protocol()['protocol_sha256'])
    else:
        train(json.loads(args.protocol.read_text()),args.output,args.qualified_dir)


if __name__=='__main__':main()
