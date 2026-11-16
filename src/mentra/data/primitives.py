"""Read-only checks for owner-supplied reasoning data; comparison-only TRAIN selection."""
from __future__ import annotations

import hashlib
import json
import re
import zipfile
from collections import Counter

from ..tokenization.bpe import digest

ROOT='mentra_reasoning_primitives_v01/'
SPLITS=('train','dev','test_length')
HIGH={'larger','taller','heavier','older','faster'}
LOW={'smaller','shorter','lighter','younger','slower'}
SUPER_HIGH={'largest','tallest','heaviest','oldest','fastest'}
SUPER_LOW={'smallest','shortest','lightest','youngest','slowest'}
ORD=('first','second','third','fourth','fifth','sixth','seventh','eighth')


def solve(stage,prompt):
    """Offline data validation only; this oracle is never called by neural inference."""
    if stage=='same_different':
        a,b=prompt.split(' compared with ');return 'SAME' if a==b else 'DIFFERENT'
    if stage=='matching':
        body,question=prompt.rsplit('. What matches ',1);value=question.removesuffix('?')
        pairs=[tuple(p.split(' = ')) for p in body.split(', ')]
        choices=[b for a,b in pairs if a==value]+[a for a,b in pairs if b==value]
        if len(choices)!=1:raise ValueError('ambiguous mapping')
        return choices[0]
    if stage=='position':
        match=re.fullmatch(r'Which position is (\S+) in (.+)\?',prompt)
        if match:return ORD[match[2].split(', ').index(match[1])]
        match=re.fullmatch(r'What is (\w+) in (.+)\?',prompt)
        return match[2].split(', ')[-1 if match[1]=='last' else ORD.index(match[1])]
    if stage=='ordering':
        match=re.fullmatch(r'Arrange (.+) (?:from|in) (.+)\.',prompt)
        values=match[1].split(', ');direction=match[2]
        if direction in {'smallest to largest','largest to smallest'}:
            return ', '.join(map(str,sorted(map(int,values),reverse=direction=='largest to smallest')))
        if direction not in {'alphabetical order','reverse alphabetical order'}:raise ValueError('unknown order')
        return ', '.join(sorted(values,reverse=direction=='reverse alphabetical order'))
    if stage=='quantity':
        match=re.fullmatch(r'How many items: (.+)\?',prompt)
        if match:return str(len(match[1].split()))
        match=re.fullmatch(r'How many (\S) in: (.+)\?',prompt)
        return str(match[2].split().count(match[1]))
    if stage=='relationships':
        statements=re.findall(r'(\w+) is (\w+) than (\w+)\.',prompt);edges=set()
        for a,relation,b in statements:
            if relation not in HIGH|LOW:raise ValueError('unknown relationship')
            edges.add((a,b) if relation in HIGH else (b,a))
        remaining={x for edge in edges for x in edge};order=[]
        while remaining:
            heads=remaining-{b for a,b in edges if a in remaining and b in remaining}
            if len(heads)!=1:raise ValueError('cyclic or non-total relationship order')
            first=heads.pop();order.append(first);remaining.remove(first)
        question=prompt.rsplit('Which is ',1)[1].removesuffix('?')
        if question=='in the middle':return order[len(order)//2]
        if question in SUPER_HIGH:return order[0]
        if question in SUPER_LOW:return order[-1]
    raise ValueError('unsupported prompt: '+prompt)


def load_package(path):
    with zipfile.ZipFile(path) as archive:
        checks=json.loads(archive.read(ROOT+'metadata/sha256_manifest.json'))
        for name,expected in checks.items():
            if hashlib.sha256(archive.read(ROOT+name)).hexdigest()!=expected:raise ValueError('package hash mismatch: '+name)
        manifest=json.loads(archive.read(ROOT+'manifest.json'));data={};seen=set();ids=set()
        for split in SPLITS:
            rows=[json.loads(line) for line in archive.read(ROOT+split+'/reasoning_drills.jsonl').decode().splitlines() if line.strip()]
            for r in rows:
                if r['split']!=split or r['id'] in ids or r['prompt'] in seen:raise ValueError('duplicate ID/prompt or mislabeled split')
                ids.add(r['id']);seen.add(r['prompt'])
                if r['text']!=f"Question: {r['prompt']}\nAnswer: {r['answer']}":raise ValueError('inconsistent text')
                if hashlib.sha256(r['text'].encode()).hexdigest()!=r['source_sha256']:raise ValueError('record hash mismatch')
                if solve(r['stage'],r['prompt'])!=r['answer']:raise ValueError('incorrect teacher answer: '+r['id'])
            if len(rows)!=manifest['counts'][split]['records'] or dict(Counter(r['stage'] for r in rows))!=manifest['counts'][split]['by_stage']:
                raise ValueError('manifest count mismatch')
            data[split]=rows
    audit={'records':sum(map(len,data.values())),'all_answers_verified':True,
           'counts':{s:len(r) for s,r in data.items()},'comparison_counts':{},'family_overlap':{},
           'warnings':['README rounded split sizes differ from the manifest',
                       'same/different TRAIN labels are near-balanced, not exactly 50/50',
                       'level 4 mixes length changes, larger numerals and familiar short items; not a pure length test']}
    for split,rows in data.items():
        comparisons=[r for r in rows if r['stage']=='same_different'];audit['comparison_counts'][split]=dict(Counter(r['answer'] for r in comparisons))
    for a,b in [('train','dev'),('train','test_length'),('dev','test_length')]:
        audit['family_overlap'][a+'/'+b]=len({family(operands(r['prompt'])) for r in data[a] if r['stage']=='same_different'} &
                                           {family(operands(r['prompt'])) for r in data[b] if r['stage']=='same_different'})
    return data,audit


def operands(prompt):
    if ' compared with ' in prompt:return tuple(prompt.split(' compared with '))
    if prompt.startswith('SAME? '):return tuple(prompt[6:].split(' | '))
    raise ValueError('unsupported comparison wording')


def family(values):return tuple(sorted(v.casefold() for v in values))


def item(values,identity,split,source):
    a,b=values;question=f'{a} compared with {b}'
    answer='SAME' if a==b else 'DIFFERENT'
    row={'id':identity,'prompt':f'Question: {question}\nAnswer: ','question':question,'answer':answer,
         'operands':[a,b],'partition':split,'domain':'numbers' if a.isascii() and b.isascii() and a.isdigit() and b.isdigit() else 'text',
         'source':source}
    return {**row,'sha256':digest(row)}


def build_comparisons(data,previous=()):
    old_families={family(operands(r.get('question',r['prompt']))) for r in previous}
    protected=old_families|{family(operands(r['prompt'])) for s in ('dev','test_length') for r in data[s] if r['stage']=='same_different'}
    groups=[];seen=set();rejected=0
    originals=[r for r in data['train'] if r['stage']=='same_different']
    for r in originals:
        a,b=operands(r['prompt'])
        if r['answer']!='DIFFERENT':continue
        quartet=[(a,a),(a,b),(b,b),(b,a)];key=family((a,b))
        if key in seen:continue
        if any(family(values) in protected for values in quartet):rejected+=1;continue
        seen.add(key);group_id='quad-'+digest(key)[:20]
        groups.append({'id':group_id,'source_id':r['id'],
            'items':[item(v,f'{group_id}-{i}','train',r['id']) for i,v in enumerate(quartet)]})
    if len(groups)<32:raise ValueError('insufficient leak-free counterfactual groups')
    evaluations={};eval_used=set(old_families)
    for split in ('dev','test_length'):
        rows=[]
        for r in sorted(data[split],key=lambda r:digest(r['id'])):
            if r['stage']!='same_different':continue
            values=operands(r['prompt']);key=family(values)
            if key in eval_used:continue
            eval_used.add(key);rows.append(item(values,r['id'],split,'provided '+split))
        selected=[]
        for answer in ('SAME','DIFFERENT'):
            candidates=[r for r in rows if r['answer']==answer]
            if len(candidates)<64:raise ValueError('insufficient independent provided evaluation cases')
            selected.extend(candidates[:64])
        evaluations[split]=selected
    train_families={family(r['operands']) for g in groups for r in g['items']}
    for rows in evaluations.values():
        if train_families & {family(r['operands']) for r in rows}:raise ValueError('TRAIN/evaluation family overlap')
    return groups,evaluations,{'counterfactual_groups':len(groups),'rejected_source_groups':rejected,
                               'protected_families':len(protected),'raw_comparison_train':len(originals)}


def private_comparisons(data, previous=()):
    """Fresh operand-disjoint probes; never derive corrections from their outcomes."""
    import random
    import string
    used={v.casefold() for rows in data.values() for r in rows if r['stage']=='same_different' for v in operands(r['prompt'])}
    used|={v.casefold() for r in previous for v in operands(r.get('question',r['prompt']))}
    rng=random.Random(38124);result=[];families=set()
    for domain,settings in [('text',[(2,16),(3,16),(4,16),(5,16)]),('numbers',[(3,32),(4,16),(5,16)])]:
        for length,count in settings:
            for answer in ('SAME','DIFFERENT'):
                for _ in range(count//2):
                    for _ in range(20000):
                        def draw(domain=domain,length=length):
                            if domain=='numbers':return str(rng.randrange(10**(length-1),10**length))
                            return ''.join(rng.choice(string.ascii_letters) for _ in range(length))
                        a=draw();b=a if answer=='SAME' else draw();key=family((a,b))
                        if a.casefold() in used or b.casefold() in used or key in families or (a==b)!=(answer=='SAME'):continue
                        families.add(key);result.append(item((a,b),f'private-{len(result):03d}','private','fresh private operand families'));break
                    else:raise ValueError('insufficient fresh private operands')
    return result
