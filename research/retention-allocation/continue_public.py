"""One bounded continuation using a predeclared targeted replay schedule."""
import json
from pathlib import Path

import torch

from mentra.artifacts.checkpoints import atomic_torch_save,file_sha256,load_checkpoint,model_from_checkpoint,training_state
from mentra.data.foundations import digest,make_lessons
from mentra.evaluation.operations import qualifies,score_operations
from mentra.training.lessons import fit_lesson,weight_digest
from mentra.training.scaffolds import load_public_lesson
from mentra.training.trainer import _save_json


def run():
    root=Path('output/retention-continuation')
    if root.exists():raise ValueError('output already exists')
    parent_path=Path('output/retention-allocation/targeted16-candidate.pt')
    origin_hash=file_sha256(parent_path)
    parent=load_checkpoint(parent_path)
    if parent.get('foundation',{}).get('experiment_arm')!='targeted16' or not parent['foundation'].get('public_validation_pass'):
        raise ValueError('passing targeted16 checkpoint required')
    expected=json.loads(Path('research/comparison-scaffold/preparation-audit.json').read_text())['split_sha256']
    data=Path('output/comparison-scaffold-prepared')
    previous=list(make_lessons()[:3])+[load_public_lesson(data,n,expected) for n in ('symbol','position1','position2')]
    quotas=[{'engine':1,'copy_symbol':1,'copy_sequence':2,'symbol':4,'position1':4,'position2':4},
            {'engine':1,'copy_symbol':1,'copy_sequence':2,'symbol':2,'position1':2,'position2':4,'position3':4},
            {'engine':1,'copy_symbol':1,'copy_sequence':2,'symbol':2,'position1':2,'position2':4,'position3':2,'combine':2}]
    root.mkdir(parents=True)
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    protocol={'parent_sha256':origin_hash,'stage_cap':1000,'seeds':[80,81,82],
              'replay_quotas':quotas,'batch_size':32,'new_slots':16,'replay_slots':16,
              'confirmation_opened':False,'officially_accepted':False,
              'source_sha256':{str(p.relative_to(Path('src/mentra'))):file_sha256(p) for p in Path('src/mentra').rglob('*.py')}}
    _save_json(protocol,root/'protocol.json');results=[]
    for i,name in enumerate(('position3','combine','same')):
        torch.manual_seed(80+i)
        parent=load_checkpoint(parent_path)
        parent_hash=file_sha256(parent_path)
        model=model_from_checkpoint(parent,torch.device('cpu'))
        inherited=weight_digest(model)
        if inherited!=parent['foundation']['final_weights_sha256']:raise ValueError('parent fingerprint mismatch')
        lesson=load_public_lesson(data,name,expected)
        before={p.name:score_operations(model,p.validation) for p in previous}
        opt,trained,rng=fit_lesson(model,lesson,previous,max_steps=1000,seed=80+i,
                     progress_path=root/f'{name}-progress.json',balanced_answers=True,
                     replay_slots=16,replay_quota=quotas[i])
        current=score_operations(model,lesson.validation)
        retained={p.name:score_operations(model,p.validation) for p in previous}
        passed=qualifies(name,current) and all(qualifies(p.name,retained[p.name]) and
                    retained[p.name]['accuracy']>=before[p.name]['accuracy']-.05-1e-9 for p in previous)
        state=training_state(model=model,optimizer=opt,step=parent['step']+trained['selected_step'],
                    data={'train_sha256':digest(lesson.train),'validation_sha256':digest(lesson.validation)},
                    training=protocol,best_val_loss=trained['selected_validation_loss'])
        state['cpu_rng_state']=rng
        state['foundation']={'lesson':name,'parent_sha256':parent_hash,
                    'public_validation_pass':passed,'development_pass':False,'officially_accepted':False,
                    'initial_weights_sha256':inherited,'final_weights_sha256':weight_digest(model)}
        path=root/f'{name}-candidate.pt';sha=atomic_torch_save(state,path)
        results.append({'lesson':name,'public_validation_pass':passed,'validation':current,
                    'retention_before':before,'retention_after':retained,'training':trained,
                    'candidate_sha256':sha,'parent_sha256':parent_hash})
        _save_json({'protocol':protocol,'results':results,'confirmation_opened':False,
                    'status':'complete_public_only' if passed and i==2 else
                    'public_stage_pass' if passed else 'public_gate_failed'},root/'report.json')
        print(json.dumps({'stage':name,'pass':passed,'validation':current['accuracy'],
                    'retention':{k:v['accuracy'] for k,v in retained.items()},
                    'steps':trained['optimizer_steps_executed']}),flush=True)
        if file_sha256(parent_path)!=parent_hash:raise RuntimeError('parent changed')
        if not passed:break
        parent_path=path;previous.append(lesson)
    return results


if __name__=='__main__':run()
