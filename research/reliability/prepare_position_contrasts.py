"""Create public selection tests which an all-string-equality shortcut cannot pass."""
import json
from dataclasses import asdict
from pathlib import Path

from mentra.data.foundations import Row,digest,positional_contrasts

if __name__=='__main__':
    root=Path('output/reliability-position-contrasts')
    if root.exists():raise ValueError('contrast output exists')
    root.mkdir();audit={}
    for split in ('train','validation'):
        records=tuple(Row(**json.loads(line)) for line in Path(f'output/reliability-fresh-public/{split}.jsonl').read_text().splitlines())
        for position in range(3):
            rows=positional_contrasts(records,position)
            name=f'position{position+1}-{split}'
            (root/f'{name}.jsonl').write_text(''.join(json.dumps(asdict(r))+'\n' for r in rows))
            audit[name]={'total':len(rows),'sha256':digest(rows),
                         'off_target_positive_count':len(rows)//4,'whole_equality_baseline_accuracy':.75}
    Path('research/reliability/position-contrast-audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    print({k:v['total'] for k,v in audit.items()})
