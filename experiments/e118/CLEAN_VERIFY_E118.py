"""Run INSIDE a freshly extracted E118 archive root. No network, no GPU."""
from pathlib import Path
import hashlib,json,sys,subprocess,os
ROOT=Path(__file__).resolve().parent.parent
manifest=json.loads((ROOT/'E118_SHA256_MANIFEST.json').read_text())
for name,sha in manifest.items():
    f=ROOT/name
    assert f.is_file() and hashlib.sha256(f.read_bytes()).hexdigest()==sha, name
print('SHA256 confirmed',len(manifest),'files')
env={**os.environ,'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1'}
subprocess.run([sys.executable,'-m','pytest','-q','test_e118_contextual.py'],cwd=ROOT/'mentra_e118',env=env,check=True)
# Recreate seed1301 from ONLY the saved parents and data, and ensure model
# fingerprints + measurements reproduce the original, not merely loose tests.
subprocess.run([sys.executable,'-c', '''
import json
from pathlib import Path
from e118_contextual_cloze import evaluate_seed
p=Path('results/seed_1301/report.json')
reference=json.loads(p.read_text())
new=evaluate_seed(1301,steps=450)
for arm in ('context_only','context_plus_memory'):
  assert new['arms'][arm]['state_fingerprint']==reference['arms'][arm]['state_fingerprint']
  for split in ('paraphrase','novel'):
    assert new['arms'][arm]['scores'][split]['correct']==reference['arms'][arm]['scores'][split]['correct']
print('seed1301 reproducible fingerprints and two exam splits verified')
'''],cwd=ROOT/'mentra_e118',env=env,check=True)
print('E118 clean verification complete')