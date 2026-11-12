"""Prepare local reservations using explicit complete prior local histories."""
import json
import runpy
from dataclasses import asdict
from pathlib import Path

from mentra.data.foundations import prepare_scaffolds

root=Path('output')
probes=runpy.run_path('research/comparison-repair/diagnose.py')['public_groups']()
seen={r.prompt:r.answer for records in probes.values() for r in records}
public_path=root/'public-diagnostic-prompts.jsonl'
if public_path.exists():
    prior={r['prompt']:r['answer'] for r in map(json.loads,public_path.read_text().splitlines())}
    if prior != seen:
        raise ValueError('historical public diagnostic reconstruction mismatch')
else:
    public_path.write_text(''.join(json.dumps(dict(prompt=p,answer=a))+'\n' for p,a in sorted(seen.items())))
history=[]
for directory in ('foundations','foundations-reproduction'):
    for lesson in ('engine','copy_symbol','copy_sequence','same'):
        history.extend(root/directory/f'{lesson}-{split}.jsonl'
                       for split in ('train','validation','exam'))
history.extend(root/'comparison-repair'/f'{split}.jsonl' for split in ('train','validation','exam'))
history.append(root/'public-diagnostic-prompts.jsonl')
datasets,audit=prepare_scaffolds(history)
destination=root/'comparison-scaffold-prepared'
if destination.exists():
    raise ValueError('refusing to overwrite reserved confirmation')
destination.mkdir()
for key,records in datasets.items():
    (destination/(key.replace('/','-')+'.jsonl')).write_text(
        ''.join(json.dumps(asdict(r))+'\n' for r in records))
summary={k:v for k,v in audit.items() if k!='pools'}
summary['counts']={k:len(v) for k,v in datasets.items()}
(destination/'manifest.json').write_text(json.dumps(audit,indent=2)+'\n')
Path('research/comparison-scaffold/preparation-audit.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps({k:summary[k] for k in ('excluded_operand_count','eligible_operand_count','counts','status')},indent=2))
