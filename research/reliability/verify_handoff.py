"""Verify portable PUBLIC data and an optional externally supplied checkpoint."""
import argparse
import json
from pathlib import Path

from mentra.artifacts.checkpoints import file_sha256,verify_checkpoint_recovery
from mentra.data.foundations import Row,digest,oracle,scaffold_answer


def verify(root,checkpoint=None):
    root=Path(root).resolve();manifest=json.loads((root/'manifest.json').read_text())
    total=0
    for name,item in manifest['files'].items():
        path=(root/name).resolve()
        if not path.is_relative_to(root):raise ValueError('data path escapes root')
        if file_sha256(path)!=item['file_sha256']:raise ValueError('file hash mismatch: '+name)
        rows=tuple(Row(**json.loads(line)) for line in path.read_text().splitlines())
        if len(rows)!=item['rows'] or digest(rows)!=item['semantic_sha256']:
            raise ValueError('semantic/count mismatch: '+name)
        if len({r.prompt for r in rows})!=len(rows):raise ValueError('duplicate prompt: '+name)
        for r in rows:
            answer=oracle(r.prompt) if r.prompt.startswith(('COPY ','START=','MAP ')) else scaffold_answer(r.prompt)
            if answer!=r.answer:raise ValueError('incorrect label: '+name)
        total+=len(rows)
    result={'public_files_verified':len(manifest['files']),'rows_verified':total,
            'reserved_confirmation_examples_included':False,'training_performed':False}
    if checkpoint:
        item=manifest['checkpoint']
        result['checkpoint']=verify_checkpoint_recovery(checkpoint,item['sha256'],item['weights_sha256'])
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data-dir',default='datasets/academy/remediation')
    p.add_argument('--checkpoint');args=p.parse_args()
    print(json.dumps(verify(args.data_dir,args.checkpoint),indent=2))
