"""Prepare public data while excluding all historical and reserved operands."""
import json
from dataclasses import asdict
from pathlib import Path

from mentra.artifacts.checkpoints import file_sha256
from mentra.data.foundations import fresh_comparison_rows


if __name__=='__main__':
    # Only reservation metadata is read. No reserved confirmation example file.
    metadata=json.loads(Path('output/comparison-scaffold-prepared/manifest.json').read_text())
    excluded=set().union(*(set(p) for p in metadata['pools'].values()))
    for path,expected in metadata['historical_sha256'].items():
        if file_sha256(path)!=expected:raise ValueError('historical source hash mismatch')
        for line in Path(path).read_text().splitlines():
            prompt=json.loads(line)['prompt']
            excluded.update(w for w in prompt.removesuffix('=').split()[1:] if len(w)==3)
    reference=json.loads(Path('research/reliability/prediction-reference.json').read_text())
    for prompt in reference['predictions']:
        excluded.update(w for w in prompt.removesuffix('=').split()[1:] if len(w)==3)
    splits,audit=fresh_comparison_rows(excluded)
    root=Path('output/reliability-fresh-public')
    if root.exists():raise ValueError('fresh data already exist; refusing overwrite')
    root.mkdir()
    for split,rows in splits.items():
        (root/f'{split}.jsonl').write_text(''.join(json.dumps(asdict(r))+'\n' for r in rows))
    audit['history_sources']=metadata['historical_sha256']
    audit['all_reserved_pools_excluded']=True
    audit['confirmation_examples_read']=False
    audit['excluded_operand_count']=len(excluded)
    (root/'audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    audit.pop('pools')
    Path('research/reliability/fresh-public-audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    print({k:len(v) for k,v in splits.items()},audit['eligible_count'])
