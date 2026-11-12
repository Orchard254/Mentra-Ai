"""Frozen three-arm PUBLIC replay experiment; no confirmation reader."""
import json
from pathlib import Path

import torch

from mentra.artifacts.checkpoints import atomic_torch_save, file_sha256, load_checkpoint, model_from_checkpoint, training_state
from mentra.data.foundations import digest, make_lessons
from mentra.evaluation.operations import qualifies, score_operations
from mentra.training.lessons import fit_lesson, weight_digest
from mentra.training.scaffolds import load_public_lesson
from mentra.training.trainer import _save_json


def run():
    root=Path('output/retention-allocation')
    if root.exists():
        raise ValueError('refusing to overwrite experiment')
    parent_path=Path('output/scaffold-public-run/position1-candidate.pt')
    parent_hash=file_sha256(parent_path)
    parent=load_checkpoint(parent_path)
    meta=parent.get('foundation',{})
    if meta.get('lesson')!='position1' or not meta.get('public_validation_pass'):
        raise ValueError('last public-passing position1 parent required')
    expected=json.loads(Path('research/comparison-scaffold/preparation-audit.json').read_text())['split_sha256']
    data=Path('output/comparison-scaffold-prepared')
    lesson=load_public_lesson(data,'position2',expected)
    previous=list(make_lessons()[:3])+[load_public_lesson(data,name,expected) for name in ('symbol','position1')]
    arms=[('uniform8',8,None),('uniform16',16,None),
          ('targeted16',16,{'engine':1,'copy_symbol':1,'copy_sequence':2,'symbol':6,'position1':6})]
    root.mkdir(parents=True)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    protocol={'parent_sha256':parent_hash,'seed':66,'step_cap':1000,'batch_size':32,
              'arms':arms,'optimizer_reset':True,'learning_rate':.001,
              'data':{'train_sha256':digest(lesson.train),'validation_sha256':digest(lesson.validation)},
              'mode':'public_diagnostics_only_no_confirmation_or_acceptance',
              'source_sha256':{str(p.relative_to(Path('src/mentra'))):file_sha256(p) for p in Path('src/mentra').rglob('*.py')}}
    _save_json(protocol,root/'protocol.json')
    results=[]
    for name,slots,quota in arms:
        torch.manual_seed(66)
        model=model_from_checkpoint(parent,torch.device('cpu'))
        inherited=weight_digest(model)
        if inherited!=meta['final_weights_sha256']:
            raise ValueError('parent weights do not match metadata')
        before={p.name:score_operations(model,p.validation) for p in previous}
        opt,trained,rng=fit_lesson(model,lesson,previous,max_steps=1000,seed=66,
                        progress_path=root/f'{name}-progress.json',balanced_answers=True,
                        replay_slots=slots,replay_quota=quota)
        current=score_operations(model,lesson.validation)
        retention={p.name:score_operations(model,p.validation) for p in previous}
        passed=qualifies(lesson.name,current) and all(qualifies(p.name,retention[p.name]) and
                retention[p.name]['accuracy']>=before[p.name]['accuracy']-.05-1e-9 for p in previous)
        state=training_state(model=model,optimizer=opt,step=parent['step']+trained['selected_step'],
                data=protocol['data'],training=protocol,best_val_loss=trained['selected_validation_loss'])
        state['cpu_rng_state']=rng
        state['foundation']={'lesson':'position2','parent_sha256':parent_hash,
                            'public_validation_pass':passed,'development_pass':False,'officially_accepted':False,
                            'initial_weights_sha256':inherited,'final_weights_sha256':weight_digest(model),
                            'experiment_arm':name}
        sha=atomic_torch_save(state,root/f'{name}-candidate.pt')
        result={'arm':name,'public_validation_pass':passed,'validation':current,
                'retention_before':before,'retention_after':retention,'training':trained,'candidate_sha256':sha}
        results.append(result)
        _save_json({'protocol':protocol,'results':results,'confirmation_opened':False},root/'report.json')
        print(json.dumps({'arm':name,'pass':passed,'validation':current['accuracy'],
                          'retention':{k:v['accuracy'] for k,v in retention.items()},
                          'steps':trained['optimizer_steps_executed']}),flush=True)
        if file_sha256(parent_path)!=parent_hash:
            raise RuntimeError('parent was modified')
    return results


if __name__=='__main__':
    run()
