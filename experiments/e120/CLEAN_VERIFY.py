"""Run inside the extracted E120 archive to reproduce checks and first seed."""
import hashlib,json,subprocess,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent

def verify():
    manifest=json.loads((ROOT/'E120_SHA256_MANIFEST.json').read_text())
    hashes=manifest['file_sha256']
    for name,expected in hashes.items():
        p=ROOT/name
        if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest()!=expected:
            raise AssertionError(f'Archive mismatch: {name}')
    print('Verified',len(hashes),'file hashes',flush=True)
    cmd=[sys.executable,'-m','pytest','-q',
         str(ROOT/'mentra_e119'/'test_e119_relations.py'),
         str(HERE/'test_e120_learned_join.py')]
    subprocess.run(cmd,cwd=str(ROOT),check=True)
    sys.path.insert(0,str(HERE))
    from e120_learned_join import train_seed
    from e120_controls import evaluate
    from e120_predict import predict
    before=json.loads((HERE/'results'/'seed_1301'/'report.json').read_text())
    current=train_seed(1301,steps=650)
    assert current['head_fingerprint']==before['head_fingerprint']
    assert current['groups']['heldout_parent_rewired']['correct']==240
    assert current['groups']['heldout_alias_rewired']['correct']==320
    assert predict('salmon','part',1301)['answer']=='fins'
    for name in hashes:
        if name.startswith('mentra_e119/') and name.endswith('.pt'):
            if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=hashes[name]:
                raise AssertionError('Old neural checkpoints changed: '+name)
    print('Reproduced seed1301 exact head fingerprint, heldout outcomes and old model hashes')

if __name__=='__main__':verify()