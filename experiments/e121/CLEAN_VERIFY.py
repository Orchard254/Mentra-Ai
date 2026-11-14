"""Clean extract, all SHA256, 3 experiments' targeted tests, deterministic retraining."""
from pathlib import Path
import zipfile,json,hashlib,subprocess,sys,os,shutil
ROOT=Path(__file__).resolve().parent.parent
ZIP=ROOT/'mentra_e121_multihop_learning.zip'
EXTRACT=ROOT/'mentra_e121_clean_verify'

def verify():
 if EXTRACT.exists():shutil.rmtree(EXTRACT)
 EXTRACT.mkdir()
 with zipfile.ZipFile(ZIP) as z:
  z.extractall(EXTRACT)
  manifest=json.loads(z.read('E121_SHA256_MANIFEST.json'))
  mismatched=[]
  for path,digest in manifest.items():
   if hashlib.sha256((EXTRACT/path).read_bytes()).hexdigest()!=digest:mismatched.append(path)
  assert not mismatched,mismatched
  print('SHA256_VERIFIED',len(manifest),flush=True)
 env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
 command=[sys.executable,'-m','pytest','-q',
          'mentra_e119/test_e119_relations.py','mentra_e120/test_e120_learned_join.py',
          'mentra_e121/test_e121_multihop.py']
 r=subprocess.run(command,cwd=EXTRACT,text=True,capture_output=True,env=env,check=True)
 print('COMBINED_TESTS',r.stdout.strip(),flush=True)
 original=json.loads((EXTRACT/'mentra_e121'/'results'/'seed_1301.json').read_text())
 code=f"""import sys
sys.path.insert(0,{str(EXTRACT/'mentra_e121')!r})
from e121_multihop import train_seed
r=train_seed(1301,steps=650)
print('RETRAIN',r['new_fingerprint'],r['results']['unseen_parent_depth4'],r['results']['unseen_parent_depth5'])
assert r['new_fingerprint']=={original['new_fingerprint']!r}
"""
 e=subprocess.run([sys.executable,'-c',code],cwd=EXTRACT,text=True,capture_output=True,env=env,check=True)
 print(e.stdout.strip(),flush=True)
 return len(manifest),r.stdout.strip(),e.stdout.strip()
if __name__=='__main__':verify()