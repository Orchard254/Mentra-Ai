"""Public diagnostic scaffold training; reserved confirmation is never opened."""
import json
from pathlib import Path

import torch

from ..artifacts.checkpoints import (
    atomic_torch_save,
    file_sha256,
    load_checkpoint,
    model_from_checkpoint,
    training_state,
)
from ..data.foundations import Lesson, Row, digest, make_lessons, scaffold_answer
from ..evaluation.operations import qualifies, score_operations
from .lessons import fit_lesson, weight_digest
from .trainer import _save_json


def load_public_lesson(directory, name, expected):
    def read(split):
        path = directory / f'{name}-{split}.jsonl'
        records = tuple(Row(**json.loads(line)) for line in path.read_text().splitlines())
        if not records or len({r.prompt for r in records}) != len(records):
            raise ValueError('empty or duplicate public rows')
        if any(scaffold_answer(r.prompt) != r.answer for r in records):
            raise ValueError('incorrect scaffold labels')
        if digest(records) != expected[f'{name}/{split}']:
            raise ValueError('public split hash mismatch')
        return records
    if name in ('symbol', 'combine'):
        train = validation = read('reproduction')
    else:
        train, validation = read('train'), read('validation')
        if {r.prompt for r in train} & {r.prompt for r in validation}:
            raise ValueError('public split leakage')
    return Lesson(name, train, validation, (), 'public diagnostic only; confirmation unopened')


def train_scaffolds(parent_path, data_dir, output_dir, audit_path, max_steps=1000):
    if not 1 <= max_steps <= 1000:
        raise ValueError('stage cap must be 1..1000')
    root, data_dir = Path(output_dir), Path(data_dir)
    if root.exists() and any(root.iterdir()):
        raise ValueError('output must be empty')
    parent_path = Path(parent_path)
    origin_path = parent_path
    origin_hash = file_sha256(parent_path)
    parent = load_checkpoint(parent_path)
    if parent.get('foundation', {}).get('lesson') != 'copy_sequence' or not parent['foundation'].get('development_pass'):
        raise ValueError('passing copying parent required')
    expected = json.loads(Path(audit_path).read_text())['split_sha256']
    lessons = [load_public_lesson(data_dir, name, expected) for name in
               ('symbol', 'position1', 'position2', 'position3', 'combine', 'same')]
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(64)
    model = model_from_checkpoint(parent, torch.device('cpu'))
    if weight_digest(model) != parent['foundation']['final_weights_sha256']:
        raise ValueError('inherited weight fingerprint mismatch')
    previous = list(make_lessons()[:3])
    boundary = {p.name: score_operations(model, p.validation)['accuracy'] for p in previous}
    root.mkdir(parents=True)
    protocol = {'mode': 'public_diagnostic_no_confirmation_or_promotion', 'seed':64,
                'stage_cap': max_steps, 'stage_order':[x.name for x in lessons],
                'balanced_binary_new_and_replay':True, 'batch_size':32,'replay_slots':8,
                'learning_rate':.001, 'optimizer_reset_per_stage':True,
                'parent_sha256':origin_hash, 'source_sha256':{
                    str(p.relative_to(Path(__file__).resolve().parents[1])):file_sha256(p)
                    for p in Path(__file__).resolve().parents[1].rglob('*.py')}}
    _save_json(protocol,root/'protocol.json')
    results=[]
    for i,lesson in enumerate(lessons):
        inherited = weight_digest(model)
        optimizer, training, rng_state = fit_lesson(model,lesson,previous,max_steps=max_steps,
                seed=64+i,progress_path=root/f'{lesson.name}-progress.json',balanced_answers=True)
        assert training['initial_weights_sha256']==inherited
        current=score_operations(model,lesson.validation)
        retention={p.name:score_operations(model,p.validation) for p in previous}
        passed=qualifies(lesson.name,current) and all(qualifies(p.name,retention[p.name]) and
                retention[p.name]['accuracy'] >= boundary[p.name]-.05-1e-9 for p in previous)
        child=training_state(model=model,optimizer=optimizer,step=parent['step']+training['selected_step'],
                data={'train_sha256':digest(lesson.train),'validation_sha256':digest(lesson.validation)},
                training=protocol,best_val_loss=training['selected_validation_loss'])
        child['cpu_rng_state']=rng_state
        child['foundation']={'lesson':lesson.name,'parent_sha256':file_sha256(parent_path),
                             'development_pass':False,'public_validation_pass':passed,
                             'officially_accepted':False,'initial_weights_sha256':inherited,
                             'final_weights_sha256':weight_digest(model)}
        path=root/f'{lesson.name}-candidate.pt'
        sha=atomic_torch_save(child,path)
        results.append({'lesson':lesson.name,'public_validation_pass':passed,'validation':current,
                        'retention':retention,'training':training,'candidate_sha256':sha,
                        'parent_sha256':child['foundation']['parent_sha256']})
        _save_json({'protocol':protocol,'results':results,'confirmation_opened':False,
                    'status':'public_sequence_complete' if passed and i==5 else
                    'public_stage_pass' if passed else 'public_gate_failed'},root/'report.json')
        print(json.dumps({'stage':lesson.name,'public_pass':passed,'validation':current['accuracy']}),flush=True)
        if not passed:
            break
        for p in previous:
            boundary[p.name] = retention[p.name]['accuracy']
        boundary[lesson.name]=current['accuracy']
        previous.append(lesson)
        parent_path=path
        parent=load_checkpoint(path)
        model=model_from_checkpoint(parent,torch.device('cpu'))
        if weight_digest(model) != training['final_weights_sha256']:
            raise RuntimeError('restored model weights do not match the recorded training result')
    # Matched-cap direct teaching control, cloned from original parent, not product lineage.
    used=sum(x['training']['optimizer_steps_executed'] for x in results)
    control=model_from_checkpoint(load_checkpoint(origin_path),torch.device('cpu'))
    scratch=type(control)(control.cfg)
    scratch_baseline=score_operations(scratch,lessons[-1].validation)
    _opt,control_training,_=fit_lesson(control,lessons[-1],list(make_lessons()[:3]),
        max_steps=used,seed=64,progress_path=root/'control-progress.json',balanced_answers=True)
    control_score=score_operations(control,lessons[-1].validation)
    if file_sha256(origin_path)!=origin_hash:
        raise RuntimeError('origin checkpoint was modified')
    _save_json({'kind':'same_copy_parent_direct_teaching_control',
        'cap_matches_scaffold_executed_steps':used,'training':control_training,
        'validation':control_score,'untrained_validation_baseline':scratch_baseline,
        'retention':{p.name:score_operations(control,p.validation) for p in make_lessons()[:3]},
        'confirmation_opened':False,'limit':'one seed, public diagnostics; no efficiency conclusion'},
        root/'control-report.json')
    return results
