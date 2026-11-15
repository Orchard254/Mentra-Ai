"""Read-only raw generations, optional exact-match probes and reproducible run reports."""
from __future__ import annotations

import json
from pathlib import Path

from ..artifacts.language import atomic_json
from ..artifacts.runs import atomic_text
from ..inference.language import sample
from ..tokenization.bpe import digest


def load_probes(curriculum):
    """Probe files are evaluation-only; their content hash participates in exact recovery."""
    mapping=curriculum.raw.get('probes',{})
    if not isinstance(mapping,dict) or set(mapping)-{s.name for s in curriculum.stages}:
        raise ValueError('probes must map stage names to evaluation JSONL paths')
    result={}
    for stage in curriculum.stages:
        path=curriculum.resolve(mapping.get(stage.name,f'probes/{stage.name}.jsonl'))
        if not path.exists():
            if stage.name in mapping:raise ValueError(f'missing probe file: {path}')
            continue
        rows=[]
        for number,line in enumerate(path.read_text(encoding='utf-8').splitlines(),1):
            if not line.strip():continue
            row=json.loads(line)
            if not isinstance(row,dict) or set(row)!={'prompt','expected'} or any(not isinstance(v,str) for v in row.values()):
                raise ValueError(f'{path}:{number}: probes require string prompt and expected fields')
            rows.append(row)
        result[stage.name]=rows
    return result


def observe(session, curriculum, probes, names):
    """No teacher output replaces the native greedy continuation; comparison is byte-for-byte text."""
    kwargs={'max_new_tokens':curriculum.raw.get('generation_tokens',40),'seed':session.options.seed,'greedy':True}
    samples=[sample(session.model,session.tokenizer,prompt,**kwargs)
             for prompt in curriculum.raw.get('sample_prompts',['A'])]
    scores={}
    for name in names:
        if name not in probes:continue
        rows=[{**sample(session.model,session.tokenizer,row['prompt'],**kwargs),'expected':row['expected']}
              for row in probes[name]]
        for row in rows:row['correct']=row['continuation']==row['expected']
        scores[name]={'correct':sum(row['correct'] for row in rows),'total':len(rows),'responses':rows,
                      'comparison':'exact, no whitespace normalization'}
    return {'samples':samples,'probes':scores}


def write_reports(folder, progress, session):
    """Regenerate disposable views from checkpoint-authoritative history, avoiding resume duplicates."""
    folder=Path(folder);results=progress['results']
    curves=[{'kind':'train',**row} for row in progress['curves']]
    retention=[]
    for result in results:
        for name,after in result['after'].items():
            before=result['before'][name]
            curves.append({'kind':'heldout','after_stage':result['stage'],'stage':name,**after})
            if name!=result['stage']:
                retention.append({'after_stage':result['stage'],'stage':name,'before':before['loss'],
                                  'after':after['loss'],'change':after['loss']-before['loss']})
    atomic_text(''.join(json.dumps(row,sort_keys=True,allow_nan=False)+'\n' for row in curves),folder/'metrics.jsonl')
    atomic_json({'rows':retention},folder/'retention.json')
    atomic_json({'initial':progress.get('initial_observations'),
                 'stages':{r['stage']:r.get('observations',{}) for r in results}},folder/'samples.json')
    summary={'identity':progress['identity'],'status':progress['status'],
             'final_heldout':progress.get('final_heldout',results[-1]['after'] if results else {}),
             'labels':sum(r['labels'] for r in progress['curves']),
             'input_tokens':sum(r['input_tokens'] for r in progress['curves']),
             'elapsed_seconds':progress['elapsed_seconds'],'execution':session.runtime.identity(),
             'hardware':session.runtime.memory(),'initial_weights_sha256':progress['initial_weights_sha256'],
             'last_good':progress['last_good'],'results':results}
    atomic_json(summary,folder/'summary.json')
    lines=['# Staged training report','',f"Status: {progress['status']}; mode: {progress['identity']['mode']}; seed: {progress['identity']['seed']}.",
           f"Device: {session.runtime.device}; precision: {session.runtime.precision}; elapsed: {progress['elapsed_seconds']:.3f} seconds.",
           f"Supervised token labels: {summary['labels']}; non-PAD input tokens computed: {summary['input_tokens']}.",
           'Evaluation and generation use FP32 on the selected device. No paid-compute price is assumed.','',
           '## Stage loss','', '| Stage | Before | After | Perplexity | Replay labels | Decision |',
           '|---|---:|---:|---:|---:|---|']
    for r in results:
        n=r['stage'];a=r['after'][n]
        lines.append(f"| {n} | {r['before'][n]['loss']:.6f} | {a['loss']:.6f} | {a['perplexity']:.6f} | {r['replay_labels']} | {'PASS' if r['passed'] else 'FAIL'} |")
        for reason in r['reasons']:lines.append(f'\nFailure: {reason}\n')
    lines+=['','## Retention','', '| After stage | Earlier stage | Before | After | Loss change |', '|---|---|---:|---:|---:|']
    for row in retention:lines.append(f"| {row['after_stage']} | {row['stage']} | {row['before']:.6f} | {row['after']:.6f} | {row['change']:+.6f} |")
    lines+=['','## Final held-out loss','', '| Stage | Loss | Tokens |','|---|---:|---:|']
    for name,row in summary['final_heldout'].items():lines.append(f"| {name} | {row['loss']:.6f} | {row['tokens']} |")
    lines+=['','## Unedited generations and probes','', 'Strings below are JSON-escaped; full token IDs and probe responses are in `samples.json`.','']
    for r in results:
        lines.append(f"### After {r['stage']}\n")
        for row in r.get('observations',{}).get('samples',[]):
            lines.append(f"Prompt: {json.dumps(row['prompt'],ensure_ascii=True)}\n\nOutput: {json.dumps(row['continuation'],ensure_ascii=True)}\n")
        for name,score in r.get('observations',{}).get('probes',{}).items():
            lines.append(f"Probe {name}: {score['correct']}/{score['total']} exact matches.\n")
    lines+=['','## Reproducibility','',f"Tokenizer SHA-256: `{progress['identity']['tokenizer_sha256']}`.",
            f"Initial weights SHA-256: `{progress['initial_weights_sha256']}`.",
            f"Dataset split SHA-256: `{progress['identity']['data_sha256']}`.",
            f"Last good checkpoint: `{progress['last_good']}`.",
            'All model, optimizer, split, curriculum, RNG and execution settings are recorded in native snapshots.',
            'Loss checks measure public held-out prediction; they do not establish understanding or grammatical mastery.',
            'Tokenizer fitting sees TRAIN text from all stages. Shuffled controls likewise intentionally see all TRAIN stages.',
            'Exact duplicate checks do not detect paraphrases or related source families. Review your data accordingly.','']
    atomic_text('\n'.join(lines),folder/'report.md')
    return summary


def probes_hash(probes):return digest(probes)


def compare_runs(paths):
    """Keep every seed visible; warn about unmatched budgets, parents or incomplete runs."""
    runs=[]
    for path in paths:
        path=Path(path)
        files=[path/'summary.json'] if (path/'summary.json').exists() else sorted(path.glob('seed-*/summary.json'))
        if not files:raise ValueError(f'no run summaries in {path}')
        runs.extend((str(f.parent),json.loads(f.read_text())) for f in files)
    labels=[f"{path} ({r['identity']['mode']},seed={r['identity']['seed']})" for path,r in runs]
    print('stage | '+' | '.join(labels))
    names=list(dict.fromkeys(n for _,r in runs for n in r['final_heldout']))
    for name in names:
        print(name+' | '+' | '.join(f"{r['final_heldout'][name]['loss']:.6f}" if name in r['final_heldout'] else 'not evaluated' for _,r in runs))
    print('labels | '+' | '.join(str(r['labels']) for _,r in runs))
    print('input tokens | '+' | '.join(str(r['input_tokens']) for _,r in runs))
    print('seconds | '+' | '.join(f"{r['elapsed_seconds']:.3f}" for _,r in runs))
    for key in ('curriculum_sha256','data_sha256','tokenizer_sha256','engine_sha256'):
        if len({r['identity'][key] for _,r in runs})>1:print('WARNING: unmatched '+key)
    parents={r['initial_weights_sha256'] for _,r in runs if r['identity']['seed']==runs[0][1]['identity']['seed']}
    if len(parents)>1:print('WARNING: same-seed initial weights differ')
    if len({r['labels'] for _,r in runs})>1 or any(r['status']!='complete' for _,r in runs):
        print('WARNING: incomplete or unequal label budgets; these are not matched-budget completed runs')
    print('Budget matches supervised labels; replay can change computed contexts and wall time. Gates stop every mode on failure.')
    print('prompt | '+' | '.join(labels))
    samples=[]
    for _,r in runs:
        last=r['results'][-1].get('observations',{}).get('samples',[]) if r['results'] else []
        samples.append({row['prompt']:row['continuation'] for row in last})
    for prompt in dict.fromkeys(p for rows in samples for p in rows):
        print(json.dumps(prompt)+' | '+' | '.join(json.dumps(rows.get(prompt),ensure_ascii=True) for rows in samples))
    return runs
