"""Run from extracted archive root, validates hashes and reproduces source seed 1301."""
from pathlib import Path
import hashlib,json,subprocess,sys,os
ROOT=Path(__file__).resolve().parent.parent
manifest=json.loads((ROOT/'E117_SHA256_MANIFEST.json').read_text())
for path,sha in manifest.items():
    fn=ROOT/path
    assert fn.is_file() and hashlib.sha256(fn.read_bytes()).hexdigest()==sha,(path,'mismatch')
print('file hashes verified',len(manifest))
env={**os.environ,'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1'}
subprocess.run([sys.executable,'-m','pytest','-q','test_e117_repair.py'],cwd=ROOT/'mentra_e117',env=env,check=True)
# Reproduce just one trained new candidate from the exact E116 snapshots.
subprocess.run([sys.executable,'-c', '''
from e117_open_vocabulary_repair import *
words,splits,states=build_split()
tr,dv,_=make_training_words(words,splits,states,1301)
new,record,_=train_one(1301,tr,dv,325,save_name='retrained_validation_1301.pt')
expected=load_new(1301)
assert fingerprint(new)==fingerprint(expected), 'E117 retrain fingerprint mismatch'
(OUT/'retrained_validation_1301.pt').unlink()
print('retrain exact fingerprint',fingerprint(new))
'''],cwd=ROOT/'mentra_e117',env=env,check=True)