"""Extract the owner ZIP into a separate temporary directory and verify all.

Run after BUILD_ARCHIVE.py. This script never modifies the original trained
checkpoints; retraining happens in a copied extracted working directory.
"""
from pathlib import Path
import tempfile,zipfile,json,hashlib,subprocess,sys,os
ROOT=Path(__file__).resolve().parent.parent
ZIP=ROOT/'mentra_e124_source_reliability.zip'

def run():
 with tempfile.TemporaryDirectory(prefix='e124_clean_') as scratch:
  d=Path(scratch)
  with zipfile.ZipFile(ZIP) as z:
   z.extractall(d)
  manifest=json.loads((d/'E124_SHA256_MANIFEST.json').read_text())
  for f in manifest['files']:
   p=d/f['path']
   assert p.is_file() and hashlib.sha256(p.read_bytes()).hexdigest()==f['sha256'],f['path']
  tests=['mentra_e119/test_e119_relations.py','mentra_e120/test_e120_learned_join.py',
   'mentra_e121/test_e121_multihop.py','mentra_e122/test_e122_unknown_stop.py',
   'mentra_e123/test_e123_evidence.py','mentra_e124/test_e124_trust.py']
  env={**os.environ,'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'}
  res=subprocess.run([sys.executable,'-m','pytest','-q',*tests],cwd=d,env=env,capture_output=True,text=True,timeout=180)
  assert res.returncode==0,res.stdout+'\n'+res.stderr
  # Regression check: true optimizer update in cleanroom must reproduce saved fingerprint.
  code='''import e124_trust as T;from e119_relational_transfer import fingerprint
orig=T.load(1301)[1]["fingerprint"]
new,ck,_=T.fit_one(1301)
assert fingerprint(new)==orig,(fingerprint(new),orig)
print("EXACT_NEW_WEIGHT_FINGERPRINT",orig)
'''
  train=subprocess.run([sys.executable,'-c',code],cwd=d/'mentra_e124',env=env,capture_output=True,text=True,timeout=180)
  assert train.returncode==0,train.stdout+'\n'+train.stderr
  parent=json.loads((d/'E123_SHA256_MANIFEST.json').read_text())
  assert all((d/e['path']).is_file() for e in parent['files'])
  message=f"VERIFIED {len(manifest['files'])} SHA256 file digests\n{res.stdout.strip()}\n{train.stdout.strip()}\nPARENT {len(parent['files'])} inherited sha entries preserved\n"
  print(message)
  return message
if __name__=='__main__':run()