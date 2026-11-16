"""Controlled loss ablation on verified owner-supplied comparisons; accepted V2 parent required."""
from __future__ import annotations

import argparse
import gc
import json
from dataclasses import asdict
from pathlib import Path

import torch
from train_foundation_comparison import retention

from mentra.artifacts.checkpoints import file_sha256
from mentra.artifacts.language import atomic_json, load, restore_model, tokenizer_from_state
from mentra.artifacts.runs import atomic_text, run_lock
from mentra.data.documents import load_documents
from mentra.data.primitives import build_comparisons, family, item, load_package, operands, private_comparisons
from mentra.inference.language import sample_many
from mentra.tokenization.bpe import digest
from mentra.training.answers import supervised
from mentra.training.language import LanguageOptions
from mentra.training.relational import MODES, engine_hash, train_relational

ROOT=Path(__file__).resolve().parents[1]


def assess_sets(model,tokenizer,sets):
    prompts=list(dict.fromkeys(r['prompt'] for rows in sets.values() for r in rows))
    responses={r['prompt']:r for r in sample_many(model,tokenizer,prompts,max_new_tokens=16,batch_size=8)}
    result={}
    for name,rows in sets.items():
        raw=[]
        for r in rows:
            response=responses[r['prompt']];text=response['continuation'].strip()
            raw.append({'id':r['id'],'domain':r['domain'],'expected':r['answer'],'response':response,
                        'correct':text==r['answer'],'format_compliant':text in {'SAME','DIFFERENT'}})
        groups={}
        for domain in sorted({r['domain'] for r in rows}):
            for answer in ('SAME','DIFFERENT'):
                subset=[r for r in raw if r['domain']==domain and r['expected']==answer]
                groups[domain+'/'+answer]={'correct':sum(r['correct'] for r in subset),'count':len(subset)}
        result[name]={'correct':sum(r['correct'] for r in raw),'count':len(raw),
                      'accuracy':sum(r['correct'] for r in raw)/len(raw),
                      'format_compliance':sum(r['format_compliant'] for r in raw)/len(raw),'groups':groups,'raw':raw}
    return result


def prior_sources(state,path):
    records={r['id']:r for r in load_documents(path)};train=[];dev=[]
    for identity,sha,split in state['sources']['receipts']:
        if identity not in records or records[identity]['sha256']!=sha or records[identity]['split']!=split:
            raise ValueError('previous accepted corpus source changed')
        (train if split=='train' else dev).append(records[identity])
    return list({r['id']:r for r in train}.values()),list({r['id']:r for r in dev}.values())


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint','parent-record','prior-corpus','dataset-zip','previous-run','out'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--parent-sha256',required=True);p.add_argument('--steps',type=int,default=340)
    p.add_argument('--max-seconds',type=float,default=900);p.add_argument('--prepare-only',action='store_true')
    p.add_argument('--resume',action='store_true')
    args=p.parse_args();torch.set_num_threads(1)
    if args.steps<1 or args.steps%17:p.error('--steps must be a positive multiple of 17')
    state=load(args.checkpoint,expected_sha256=args.parent_sha256);tokenizer=tokenizer_from_state(state)
    record=json.loads(args.parent_record.read_text())
    if (record.get('digest')!=digest({k:v for k,v in record.items() if k!='digest'}) or
        record.get('status')!='accepted_development' or record['checkpoint_sha256']!=args.parent_sha256 or
        record['weights_sha256']!=state['weights_sha256']):raise ValueError('unverified accepted student')
    previous=[json.loads(line) for name in ('train.jsonl','heldout.jsonl')
              for line in (args.previous_run/name).read_text().splitlines() if line.strip()]
    data,audit=load_package(args.dataset_zip);groups,sets,selection=build_comparisons(data,previous)
    sets['private']=private_comparisons(data,previous)
    # Only actual comparison-training operand lengths define this diagnostic.
    maxima={}
    for group in groups:
        for r in group['items']:maxima[r['domain']]=max(maxima.get(r['domain'],0),max(map(len,r['operands'])))
    blocked={family(operands(r.get('question',r['prompt']))) for r in previous};seen=set();strict=[]
    for r in data['test_length']:
        if r['stage']!='same_different':continue
        values=operands(r['prompt']);key=family(values);i=item(values,r['id'],'test_length','provided strict-length subset')
        if key not in blocked|seen and max(map(len,values))>maxima[i['domain']]:strict.append(i);seen.add(key)
    if not strict:raise ValueError('missing strictly longer test questions')
    sets['strict_length']=strict
    unique={r['prompt']:r for g in groups for r in g['items']}
    sets['train_audit']=[]
    for label in ('SAME','DIFFERENT'):
        sets['train_audit'].extend(sorted([r for r in unique.values() if r['answer']==label],key=lambda r:digest(r['id']))[:64])
    old,dev=prior_sources(state,args.prior_corpus)
    prepared=[[supervised(r['prompt'],r['answer'],tokenizer,128) for r in group['items']] for group in groups]
    token_lengths=[len(x) for g in prepared for x,_ in g]
    options=LanguageOptions(experiment=True,model=state['config'],total_steps=args.steps,sequence_length=128,
        batch_size=4,learning_rate=.0003,seed=42,device='cpu',max_runtime_seconds=args.max_seconds,
        lesson_id='V2/Academy/same-different-objectives-002')
    source_paths=['scripts/run_relational_objectives.py','src/mentra/data/primitives.py','src/mentra/training/relational.py',
                  'src/mentra/training/session.py','src/mentra/inference/language.py','src/mentra/training/answers.py','scripts/train_foundation_comparison.py']
    contract={'schema':'mentra-relational-objectives-v1','parent_sha256':args.parent_sha256,
        'parent_weights_sha256':state['weights_sha256'],'tokenizer_sha256':tokenizer.sha256,
        'archive_sha256':file_sha256(args.dataset_zip),'group_sha256':digest(groups),
        'evaluation_sha256':{n:digest(rows) for n,rows in sets.items()},'options':asdict(options),
        'modes':MODES,'new_labels_per_update':60,'new_labels_total':60*args.steps,
        'replay_labels_total':60*args.steps*3//17,'replay_fraction':.15,
        'objective_specs':{'uniform':'mean answer-token CE including EOS',
                           'decision':'0.8*first-answer-token CE + 0.2*remaining-answer-token CE',
                           'paired':'(decision loss + 0.2*softplus(1 - paired log-odds difference))/1.2'},
        'train_groups':len(groups),'unique_train_questions':len(unique),'evaluation_counts':{n:len(v) for n,v in sets.items()},
        'tokenization':{'frozen':True,'max_supervised_sequence_tokens':max(token_lengths),
                        'mean_supervised_sequence_tokens':sum(token_lengths)/len(token_lengths)},
        'source_sha256':{f:file_sha256(ROOT/f) for f in source_paths},'relational_engine_sha256':engine_hash(),
        'primary_arm':'paired','criteria':{'private_accuracy':.8,'parent_improvement':.25,'control_margin':.15,
            'private_group_accuracy':.75,'format_compliance':.95,'strict_length_accuracy':.75,'retention_regression':.25},
        'mechanism_claims':{'decision_benefit_minimum_over_uniform':.05,'pair_benefit_minimum_over_decision':.05},
        'scoring':'actual native greedy output, exact after boundary whitespace removal; raw responses preserved',
        'limitations':['one seed; public-format synthetic comparisons, not sealed or general reasoning mastery',
                       'supplied length set is mixed; strict_length overlaps that set and is not independent evidence',
                       'group-derived positives repeat across counterfactual groups; unique prompts reported separately',
                       'matched optimizer updates and supervised labels; actual input tokens/FLOPs/time can differ',
                       'retention uses previous heldout LM loss, not certified prior behavioral task skills'],
        'authorization':'owner requested decision-focused learning, paired comparison and supplied these examples; selected same_different only'}
    parent={'path':str(args.checkpoint.resolve()),'sha256':args.parent_sha256};out=args.out.resolve()
    with run_lock(out):
        registration=out/'protocol.json'
        if registration.exists():
            existing=json.loads(registration.read_text())
            if not args.resume or digest(existing)!=digest(contract):raise ValueError('existing run or changed recovery contract')
        else:
            if args.resume:raise ValueError('no registered run to recover')
            atomic_json(contract,registration);atomic_json({'package':audit,'selection':selection,'max_train_lengths':maxima},out/'data-audit.json')
            atomic_text(''.join(json.dumps(g)+'\n' for g in groups),out/'train-groups.jsonl')
            for name,rows in sets.items():atomic_text(''.join(json.dumps(r)+'\n' for r in rows),out/(name+'.jsonl'))
        if args.prepare_only:print(json.dumps({'out':str(out),'audit':audit,'selection':selection,'contract':contract},indent=2));return
        baseline=out/'parent.json'
        if baseline.exists():before=json.loads(baseline.read_text())
        else:
            model=restore_model(state);before={'assessments':assess_sets(model,tokenizer,sets),
                                               'retention':retention(model,dev,tokenizer)}
            atomic_json(before,baseline);del model;gc.collect()
        arms={}
        for mode in ('unrelated','uniform','decision','paired'):
            report_path=out/(mode+'.json')
            if report_path.exists():
                arms[mode]=json.loads(report_path.read_text())
                load(arms[mode]['training']['checkpoint'],expected_sha256=arms[mode]['training']['checkpoint_sha256']);continue
            print('START '+mode,flush=True)
            session,training=train_relational(state,tokenizer,groups,old,out/mode,options,parent,mode,prepared_groups=prepared)
            report={'training':training,'assessments':assess_sets(session.model,tokenizer,sets),
                    'retention':retention(session.model,dev,tokenizer)}
            atomic_json(report,report_path);arms[mode]=report;del session;gc.collect()
        if len({arms[m]['training']['schedule_sha256'] for m in ('uniform','decision','paired')})!=1:
            raise ValueError('objective arms did not receive identical exposures')
        c=contract['criteria'];primary=arms['paired'];score=primary['assessments']['private'];reasons=[]
        if not all(a['training']['complete'] and a['training']['parameter_delta_l2']>0 for a in arms.values()):reasons.append('incomplete budgets or no weight update')
        if score['accuracy']<c['private_accuracy']:reasons.append('private accuracy below 80%')
        if score['accuracy']-before['assessments']['private']['accuracy']<c['parent_improvement']:reasons.append('insufficient parent improvement')
        if score['accuracy']-arms['unrelated']['assessments']['private']['accuracy']<c['control_margin']:reasons.append('insufficient unrelated-control advantage')
        if score['format_compliance']<c['format_compliance']:reasons.append('format failure')
        for name,group in score['groups'].items():
            if not group['count'] or group['correct']/group['count']<c['private_group_accuracy']:reasons.append('failed private group '+name)
        if primary['assessments']['strict_length']['accuracy']<c['strict_length_accuracy']:reasons.append('strict length transfer below 75%')
        for stage,metric in before['retention'].items():
            if primary['retention'][stage]['loss']-metric['loss']>c['retention_regression']:reasons.append('retention regression '+stage)
        benefits={'decision_minus_uniform':arms['decision']['assessments']['private']['accuracy']-arms['uniform']['assessments']['private']['accuracy'],
                  'paired_minus_decision':score['accuracy']-arms['decision']['assessments']['private']['accuracy']}
        result={'protocol':contract,'parent':before,'arms':arms,'mechanism_benefits':benefits,
                'decision':{'status':'rejected' if reasons else 'accepted_scoped_candidate','reasons':reasons,
                            'safe_checkpoint':parent if reasons else {'path':primary['training']['checkpoint'],'sha256':primary['training']['checkpoint_sha256']},
                            'original_checkpoint_overwritten':False,'advance':not reasons}}
        if file_sha256(args.checkpoint)!=args.parent_sha256:raise ValueError('accepted parent file changed')
        atomic_json(result,out/'report.json')
        lines=['# Relational objective ablation','',f"Decision: {result['decision']['status']}",'',
               '| Actual generated accuracy | Parent | Uniform | Decision-focused | Paired | Unrelated |',
               '|---|---:|---:|---:|---:|---:|']
        for name in sets:
            metrics=[before['assessments'][name]]+[arms[m]['assessments'][name] for m in ('uniform','decision','paired','unrelated')]
            lines.append('| '+name+' | '+' | '.join(f"{r['correct']}/{r['count']} ({r['accuracy']:.2%})" for r in metrics)+' |')
        lines+=['', 'Objective differences: '+json.dumps(benefits),'', 'Reasons: '+json.dumps(reasons),
                '', 'Package and split limitations: '+json.dumps(audit['warnings']),
                '', 'Full raw outputs, unchanged parent lineage, token/weight hashes, costs and per-group results are in report.json.']
        atomic_text('\n'.join(lines)+'\n',out/'report.md')
        print(json.dumps({'out':str(out),'decision':result['decision'],'mechanism_benefits':benefits},indent=2))


if __name__=='__main__':main()
