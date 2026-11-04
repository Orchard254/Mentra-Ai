"""V0.19: matched-semantics fixed versus varied structural-format CPU study.

Validation controls checkpoint selection; a sealed independent final split is
scored only after eligible checkpoints are selected. No weights are persisted.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
import time
from pathlib import Path

import torch

from .compositional_curriculum import load_model
from .contrastive_curriculum import passes_retention, retention
from .copy_curriculum import make_splits as copy_splits
from .learnability_v017 import FORMAT, PAIRS, SOURCE
from .order_curriculum import NEW_SKILLS, QUESTIONS, _v08_rehearsal_cases, _v08_retention_cases, build_dataset as order_dataset
from .qa_data import QAExample, examples as qa_examples
from .rehearsal_policy import rehearsal_skill, role_regression_failures
from .teach import qa_batch
from .tokenizer import ByteTokenizer
from .train import sample_batch
from .transfer_curriculum import normalized_role_scores, score_families
from .workflow import digest

VERSION='mentra-v0.19-matched-structure-transfer-v1'
SEEDS=(1919,1920)
TRAIN_FORMS=(FORMAT, '{a1}/{b1} > {a2}/{b2}.',
             'A:{a1} {b1}; B:{a2} {b2}.', '{a1} {b1}; next {a2} {b2}.')
VALIDATION_FORMS=('X {a1} {b1} / Y {a2} {b2}.', '{a1}*{b1}, then {a2}*{b2}.')
FINAL_FORMS=('R {a1} {b1}, S {a2} {b2}.', '{a1}={b1} to {a2}={b2}.')
VAL_PAIRS=(('abcde','defgh','fghia','efghi'),('bcdef','cdefg','ghiab','fghia'),
           ('abcde','cdefg','hiabc','fghia'),('bcdef','defgh','efghi','ghiab'))
FINAL_PAIRS=(('abcde','defgh','hiabc','ghiab'),('bcdef','cdefg','hiabc','efghi'),
             ('abcde','cdefg','fghia','hiabc'),('bcdef','defgh','fghia','efghi'))
STEPS=120
CHECKS=(40,80,120)
BATCH_SIZE=16
LR=0.00035
CLIP=1.0


def json_sha(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def pair_cases(pairs, forms):
    output={}
    for index,fmt in enumerate(forms):
        group={skill:[] for skill in NEW_SKILLS}
        for a1,a2,b1,b2 in pairs:
            if len({a1,a2,b1,b2})!=4:raise ValueError('Repeated actor/action')
            for values in ((a1,a2,b1,b2),(a2,a1,b2,b1)):
                sentence=fmt.format(a1=values[0],a2=values[1],b1=values[2],b2=values[3])
                for skill,answer in zip(NEW_SKILLS,values):
                    row=QAExample(sentence+'\n'+QUESTIONS[skill],answer,skill,sentence)
                    if len((row.prompt+row.answer+'\n').encode('utf-8'))>65:
                        raise ValueError('64-byte context exceeded')
                    group[skill].append(row)
        output[f'form_{index}']=group
    return output


def _semantics(pairs):
    return {x for p in pairs for x in (tuple(p),(p[1],p[0],p[3],p[2]))}


def check_data():
    from .recombination_v018 import CROSS_PAIRS,NEW_FORMATS
    from .transfer_curriculum import TRAIN_FORMATS as T12, VALIDATION as V12, FINAL as F12
    from .structure_benchmark import FAMILIES as F11
    from .contrastive_curriculum import VALIDATION_FORMATS as V10V, FINAL_FORMATS as V10F
    from .order_curriculum import TRAIN_FORMATS as V09T, VALIDATION_FORMATS as V09V, TEST_FORMATS as V09F
    formats=(*TRAIN_FORMS,*VALIDATION_FORMS,*FINAL_FORMS)
    if len(set(formats))!=len(formats):raise ValueError('Duplicated new template')
    old=set(T12)|set(V12.values())|set(F12.values())|set(NEW_FORMATS)|set(V10V)|set(V10F)|set(V09T)|set(V09V)|set(V09F)
    old.update(v for fam in F11.values() for v in fam.values())
    if (set(formats)-{FORMAT})&old:raise ValueError('Older structural template recycled')
    for fmt in formats:
        for key in ('a1','a2','b1','b2'):
            if fmt.count('{'+key+'}')!=1:raise ValueError('Unbalanced/duplicated role')
    # All answers are old training words, but novel combination pairs are never trained.
    original=_semantics(PAIRS); seen_cross=_semantics(CROSS_PAIRS)
    val=_semantics(VAL_PAIRS);final=_semantics(FINAL_PAIRS)
    if (val&final) or (val|final)&(original|seen_cross):
        raise ValueError('Semantic split overlap or V0.18 cross-pair reuse')
    known={w for p in PAIRS for w in p}
    if any(set(p)-known for p in (*VAL_PAIRS,*FINAL_PAIRS)):
        raise ValueError('Unseen word in known-lexeme transfer')
    # Each eval sentence appears in exactly one split, with four correct labels.
    rendered={}
    for stage,pairs,forms in [('train',PAIRS,TRAIN_FORMS),('val',VAL_PAIRS,VALIDATION_FORMS),('test',FINAL_PAIRS,FINAL_FORMS)]:
        cases=pair_cases(pairs,forms)
        stage_sentences=set()
        for group in cases.values():
            for role,rows in group.items():
                assert len(rows)==len(pairs)*2
                for row in rows:
                    if row.skill!=role:raise ValueError('Role mismatch')
                    stage_sentences.add(row.sentence)
        rendered[stage]=stage_sentences
    if any(rendered[a]&rendered[b] for a,b in [('train','val'),('train','test'),('val','test')]):
        raise ValueError('Exact sentence leakage')
    return rendered


def protocol():
    rendered=check_data()
    spec={'version':VERSION,'source':SOURCE,'source_sha256':digest(Path(SOURCE)),
          'code_sha256':digest(Path(__file__)),
          'seeds':list(SEEDS),'semantic_train_pairs':[list(p) for p in PAIRS],
          'semantic_val_pairs':[list(p) for p in VAL_PAIRS],
          'semantic_final_pairs':[list(p) for p in FINAL_PAIRS],
          'train_forms':list(TRAIN_FORMS),'validation_forms':list(VALIDATION_FORMS),
          'final_forms':list(FINAL_FORMS),'sentence_counts':{k:len(v) for k,v in rendered.items()},
          'steps_per_arm':STEPS,'batch_size':BATCH_SIZE,'learning_rate':LR,
          'gradient_clip':CLIP,'checkpoints':list(CHECKS),
          'arms':['fixed','varied'],
          'matched_update_schedule':'60% new, 10% earlier order, 10% grammar, 10% QA, 5% copying, 5% language',
          'old_skill_policy':'balanced; previous test examples excluded from rehearsal',
          'validation_selection':'retention gate, then complete 4/4 on new formats, then worst format, then minimum role',
          'strict_role_drop_limits':{'qa':0.10,'grammar':0.20,'order':0.15},
          'additional_retention':{'copy':0.10,'language_loss':0.15},
          'final_rule':'evaluate once after both seed arms selected, only if any retention-safe candidate improves complete validation; otherwise final remains sealed',
          'no_checkpoint_saved':True,'official_model_unchanged':True,
          'limitations':['Known 5-letter synthetic vocabulary, small correlated semantic-pair groups',
                         'Training vs evaluation template lengths can differ',
                         'Only two RNG seeds and one source research checkpoint; no promotion']}
    spec['protocol_sha256']=json_sha(spec)
    return spec


def verify_protocol(frozen):
    if frozen!=protocol():raise ValueError('Frozen protocol or source/code changed')
    if frozen['protocol_sha256']!=json_sha({k:v for k,v in frozen.items() if k!='protocol_sha256'}):
        raise ValueError('Tampered protocol hash')


def _new_batch_specs(seed):
    rng=random.Random(seed+57)
    out=[]
    for step in range(1,STEPS+1):
        if (step-1)%20>=12:
            out.append(None);continue
        rows=[]
        for i in range(BATCH_SIZE):
            p=PAIRS[rng.randrange(len(PAIRS))]
            values=p if not rng.randrange(2) else (p[1],p[0],p[3],p[2])
            role=NEW_SKILLS[(step+i)%len(NEW_SKILLS)]
            fmt_index=rng.randrange(len(TRAIN_FORMS))
            rows.append((values,role,fmt_index))
        out.append(rows)
    return out


def _render_new_batch(specs,arm):
    if arm not in ('fixed','varied'):raise ValueError('Invalid arm')
    rows=[]
    for values,role,idx in specs:
        fmt=TRAIN_FORMS[0 if arm=='fixed' else idx]
        rows.append(pair_cases((values,),(fmt,))['form_0'][role][0])
    return rows


def _replay_batches(seed):
    torch.manual_seed(seed+991)
    rng=random.Random(seed+991)
    token=ByteTokenizer()
    qa=qa_examples(1327)
    copies=copy_splits(202605)
    grammar_train=_v08_rehearsal_cases(808)
    grammar_val=_v08_retention_cases(808)
    old_order,_=order_dataset(910)
    text=Path('data/language_v0.2/train.txt').read_text(encoding='utf-8')
    replay=torch.tensor(token.encode(text),dtype=torch.long)
    valtext=Path('data/language_v0.2/val.txt').read_text(encoding='utf-8')
    language_val=torch.tensor(token.encode(valtext),dtype=torch.long)
    other=[]
    for step in range(1,STEPS+1):
        slot=(step-1)%20
        if slot<12:other.append(None);continue
        if slot==19:
            other.append(sample_batch(replay,BATCH_SIZE,64,'cpu'));continue
        if slot==18:pool=copies['train']
        elif slot in (16,17):pool=qa['train'][rehearsal_skill('v0.12',step,'old_qa','balanced')]
        elif slot in (14,15):pool=grammar_train[rehearsal_skill('v0.12',step,'grammar','balanced')]
        elif slot in (12,13):pool=old_order['train'][rehearsal_skill('v0.12',step,'prior_order','balanced')]
        else:raise AssertionError(slot)
        idx=[rng.randrange(len(pool)) for _ in range(BATCH_SIZE)]
        other.append(qa_batch([pool[i] for i in idx],token,'cpu'))
    return other,(qa,copies,grammar_val,old_order,language_val)


def _old_metrics(model,token,retention_data):
    qa,copies,grammar_val,old_order,language_val=retention_data
    return retention(model,token,qa,copies,grammar_val,old_order['val'],language_val)


def _passes(initial,candidate):
    from types import SimpleNamespace
    args=SimpleNamespace(qa_regression=0.10,copy_regression=0.10,
        grammar_regression=0.20,order_regression=0.15,language_regression=0.15)
    failures=role_regression_failures(normalized_role_scores(initial),normalized_role_scores(candidate))
    return (passes_retention(candidate,initial,args) and not failures),failures


def _rank(scores):
    # Absolute complete count on balanced full new-format validation first.
    families=scores['families']
    complete=sum(x['complete_sentences']['correct'] for x in families.values())
    worst=min(x['complete_sentences']['accuracy'] for x in families.values())
    min_role=min(scores['aggregate']['roles'][skill]['accuracy'] for skill in NEW_SKILLS)
    return (complete,worst,min_role)


def run(frozen,output:Path):
    if output.exists():raise FileExistsError(output)
    verify_protocol(frozen)
    torch.set_num_threads(2)
    token=ByteTokenizer()
    validation={**{f'seen_{key}':v for key,v in pair_cases(PAIRS,VALIDATION_FORMS).items()},
                **{f'cross_{key}':v for key,v in pair_cases(VAL_PAIRS,VALIDATION_FORMS).items()}}
    # No invocation of FINAL_FORMS/FINAL_PAIRS in selection path.
    results={};models={};start=time.monotonic()
    for seed in SEEDS:
        new_specs=_new_batch_specs(seed)
        old_batches,retention_data=_replay_batches(seed)
        results[str(seed)]={};models[str(seed)]={}
        for arm in ('fixed','varied'):
            torch.manual_seed(seed)
            model=load_model(SOURCE,'cpu')
            opt=torch.optim.AdamW(model.parameters(),lr=LR)
            initial=_old_metrics(model,token,retention_data)
            val0=score_families(model,validation,token)
            rank0=_rank(val0)
            best_state=copy.deepcopy(model.state_dict())
            best={'step':0,'validation':val0,'retention':initial,'rank':rank0}
            history=[]
            for step in range(1,STEPS+1):
                if new_specs[step-1] is None:x,y=old_batches[step-1]
                else:x,y=qa_batch(_render_new_batch(new_specs[step-1],arm),token,'cpu')
                model.train()
                _,loss=model(x,y)
                opt.zero_grad(set_to_none=True);loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),CLIP)
                opt.step()
                if step in CHECKS:
                    val=score_families(model,validation,token)
                    prev=_old_metrics(model,token,retention_data)
                    eligible,failures=_passes(initial,prev)
                    rank=_rank(val)
                    selected=eligible and rank>best['rank']
                    if selected:
                        best={'step':step,'validation':val,'retention':prev,'rank':rank}
                        best_state=copy.deepcopy(model.state_dict())
                    history.append({'step':step,'validation_rank':rank,'validation':val['aggregate'],
                                    'retention_pass':eligible,'role_failures':failures,
                                    'selected':selected,'last_train_loss':round(float(loss.item()),6)})
                    print('seed',seed,'arm',arm,'step',step,'validation',rank,
                          'retention',eligible,'selected',selected,flush=True)
            model.load_state_dict(best_state)
            results[str(seed)][arm]={'initial_validation':val0['aggregate'],
                                     'selected_step':best['step'],
                                     'selected_validation':best['validation'],
                                     'selected_retention':best['retention'],
                                     'history':history}
            models[str(seed)][arm]=model
    # Independent final data remains untouched on a failed validation/retention gate.
    eligible_progress=any(results[str(s)][a]['selected_step']>0 and
                          _rank(results[str(s)][a]['selected_validation'])[_RANK_COMPLETE]>0
                          for s in SEEDS for a in ('fixed','varied'))
    final_examined=False
    if eligible_progress:
        final={**{f'seen_{key}':v for key,v in pair_cases(PAIRS,FINAL_FORMS).items()},
               **{f'cross_{key}':v for key,v in pair_cases(FINAL_PAIRS,FINAL_FORMS).items()}}
        for s in SEEDS:
            for arm in ('fixed','varied'):
                results[str(s)][arm]['final_test']=score_families(models[str(s)][arm],final,token)
        final_examined=True
    if digest(Path(SOURCE))!=frozen['source_sha256']:raise RuntimeError('Modified source checkpoint')
    out={'version':VERSION,'protocol_sha256':frozen['protocol_sha256'],'source_sha256':frozen['source_sha256'],
         'no_new_weights':True,'official_model_unchanged':True,
         'all_final_results_one_time':final_examined,
         'results':results,'wall_seconds':round(time.monotonic()-start,3),
         'limitations':['Synthetic known words, only two training semantic pairs',
                        'Reused historical stable V0.10 research source checkpoint',
                        'Small related swapped pairs, no promotion or broad language claim']}
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(out,indent=2)+'\n')
    return out


_RANK_COMPLETE=0


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--freeze',type=Path)
    group.add_argument('--protocol',type=Path)
    parser.add_argument('--output',type=Path,default=Path('benchmarks/v0.19_structural_transfer.json'))
    args=parser.parse_args()
    if args.freeze:
        if args.freeze.exists():raise FileExistsError(args.freeze)
        args.freeze.parent.mkdir(parents=True,exist_ok=True)
        args.freeze.write_text(json.dumps(protocol(),indent=2)+'\n')
        print('FROZEN',protocol()['protocol_sha256'])
    else:
        v=run(json.loads(args.protocol.read_text()),args.output)
        print('DONE; independent final examined:',v['all_final_results_one_time'],
              'wall seconds:',v['wall_seconds'])

if __name__=='__main__':main()
