"""V0.20 CPU-only, train-only matched learning-rate/forgetting diagnostic.

No independent final or exposed structural validation scoring is performed.
This is not a checkpoint selection or generalization experiment.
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
from .format_transfer_v019 import (
    SOURCE, PAIRS, TRAIN_FORMS, BATCH_SIZE, CLIP, _new_batch_specs,
    _render_new_batch, _replay_batches, _old_metrics, _passes, pair_cases,
)
from .teach import qa_batch
from .tokenizer import ByteTokenizer
from .transfer_curriculum import score_families
from .workflow import digest

VERSION = 'mentra-v0.20-matched-learning-rate-diagnostic-v1'
SEEDS = (2020, 2021)
RATES = {'original': 0.00035, 'reduced': 0.00010}
STEPS = 80
CHECKS = (40, 80)
# _new_batch_specs in V0.19 deterministically supplies exactly 120 updates;
# here the first 80 are consumed. Both arms use identical examples.


def sha_json(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def training_families():
    return pair_cases(PAIRS, TRAIN_FORMS)


def describe_schedule(seed):
    new = _new_batch_specs(seed)[:STEPS]
    if len(new) != STEPS or sum(batch is not None for batch in new) != 48:
        raise ValueError('Unexpected schedule')
    # Hash semantic content, role and selected format for every new update.
    compact = [None if row is None else [(list(v), skill, fmt) for v,skill,fmt in row] for row in new]
    return {'steps': len(new), 'new_steps': 48, 'old_steps': 32,
            'new_training_schedule_sha256':sha_json(compact)}


def protocol():
    from .format_transfer_v019 import check_data
    check_data()
    p = {
        'version': VERSION,
        'code_sha256': digest(Path(__file__)),
        'v019_source_code_sha256': digest(Path(__file__).with_name('format_transfer_v019.py')),
        'source_checkpoint':SOURCE,
        'source_sha256':digest(Path(SOURCE)),
        'seeds':list(SEEDS), 'learning_rates':RATES,
        'optimizer':'AdamW', 'steps':STEPS, 'checks':list(CHECKS),
        'batch_size':BATCH_SIZE, 'gradient_clip':CLIP, 'cpu_threads':2,
        'training_semantics':[list(v) for v in PAIRS],
        'training_formats':list(TRAIN_FORMS),
        'schedule_manifest':{str(s):describe_schedule(s) for s in SEEDS},
        'matched_controls':'Identical precomputed new-task and older-skill batches, source weights, initial RNG, update positions, loss, rehearsal distribution. Change AdamW learning rate only.',
        'success_criterion':'At least one candidate must preserve every old role and improve training-sentence four-of-four accuracy beyond source in both seeds; this diagnoses learnability/retention only.',
        'replay':'V0.19 balanced, 60% new, 10% prior order, 10% grammar, 10% old QA, 5% copy, 5% language.',
        'historical_retention_gates':{'qa_role_max_drop':0.10,'grammar_role_max_drop':0.20,'prior_order_role_max_drop':0.15,'copy_max_drop':0.10,'language_loss_max_increase':0.15},
        'data_access':'ONLY V0.19 training examples and earlier retention-validation examples. V0.19 sealed final remains unread; no new independent test.',
        'retention_selection':'No checkpoints saved or selected; record old per-skill regressions at fixed steps.',
        'resource_gate':'Stop at 80 updates per arm per seed, without optimizing against scores.',
        'no_checkpoint_write':True,
        'no_promotion':True,
        'limitations':['A train-only loss/greedy probe, not generalization.', 'Two optimizer seeds sharing one pretrained research checkpoint.',
                       'Five-letter synthetic words and two training pairs; reversal samples are correlated.',
                       'Lower AdamW learning rate reduces parameter update, but also changes learning speed.'],
    }
    p['protocol_sha256']=sha_json(p)
    return p


def verify(frozen):
    if frozen!=protocol():
        raise ValueError('Protocol, code or source weights differ from frozen version')
    if frozen['protocol_sha256']!=sha_json({k:v for k,v in frozen.items() if k!='protocol_sha256'}):
        raise ValueError('Tampered self digest')


def _get_scores(model, tok, retention_data):
    trained = score_families(model, training_families(), tok)
    old = _old_metrics(model, tok, retention_data)
    return trained,old


def _essential_training(score):
    return {'complete':score['aggregate']['complete_sentences'],
            'roles':score['aggregate']['roles'],
            'worst_family':score['aggregate']['worst_family_complete']}


def run(frozen, destination):
    destination=Path(destination)
    if destination.exists():
        raise FileExistsError('Refuse report overwrite')
    verify(frozen)
    torch.set_num_threads(2)
    tok=ByteTokenizer()
    result={}
    start=time.monotonic()
    for seed in SEEDS:
        batches=_new_batch_specs(seed)[:STEPS]
        old_batches,retention_data=_replay_batches(seed)
        result[str(seed)]={}
        for arm,learning_rate in RATES.items():
            random.seed(seed);torch.manual_seed(seed)
            model=load_model(SOURCE,'cpu')
            optimizer=torch.optim.AdamW(model.parameters(),lr=learning_rate)
            train0,old0=_get_scores(model,tok,retention_data)
            history=[{'step':0,'training':_essential_training(train0),'retention':old0,
                      'eligible':True,'role_failures':{}}]
            for step in range(1,STEPS+1):
                if batches[step-1] is None:
                    x,y=old_batches[step-1]
                else:
                    x,y=qa_batch(_render_new_batch(batches[step-1],'varied'),tok,'cpu')
                model.train()
                _,loss=model(x,y)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)
                optimizer.step()
                if step in CHECKS:
                    task,old=_get_scores(model,tok,retention_data)
                    ok,failures=_passes(old0,old)
                    history.append({'step':step,'training':_essential_training(task),
                                    'retention':old,'eligible':ok,'role_failures':failures,
                                    'last_training_loss':round(float(loss.item()),6)})
                    print('seed',seed,'arm',arm,'step',step,
                          'train 4/4',task['aggregate']['complete_sentences']['correct'],'/16',
                          'retention',ok,'failures',failures,flush=True)
            result[str(seed)][arm]={'learning_rate':learning_rate,'history':history}
    if digest(Path(SOURCE))!=frozen['source_sha256']:
        raise RuntimeError('Source checkpoint modified')
    out={'version':VERSION,'protocol_sha256':frozen['protocol_sha256'],
         'source_sha256':frozen['source_sha256'],'results':result,
         'wall_seconds':round(time.monotonic()-start,3),
         'independent_final_accessed':False,'no_model_weights_saved':True,
         'status':'train-only diagnostic; no selection or promotion'}
    destination.parent.mkdir(parents=True,exist_ok=True)
    destination.write_text(json.dumps(out,indent=2)+'\n',encoding='utf-8')
    return out


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    opts=parser.add_mutually_exclusive_group(required=True)
    opts.add_argument('--freeze',type=Path)
    opts.add_argument('--protocol',type=Path)
    parser.add_argument('--output',type=Path,default=Path('benchmarks/v0.20_matched_learning_rate.json'))
    args=parser.parse_args()
    if args.freeze:
        if args.freeze.exists():raise FileExistsError(args.freeze)
        args.freeze.write_text(json.dumps(protocol(),indent=2)+'\n',encoding='utf-8')
        print('FROZEN:',protocol()['protocol_sha256'])
    else:
        result=run(json.loads(args.protocol.read_text(encoding='utf-8')),args.output)
        print('DONE',result['wall_seconds'])

if __name__=='__main__':main()
