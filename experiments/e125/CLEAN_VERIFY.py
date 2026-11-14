"""Verify ZIP contents, then clean extract and re-run all frozen-lineage tests.
Usage: python mentra_e125/CLEAN_VERIFY.py
"""
from __future__ import annotations
import json,hashlib,os,subprocess,sys,tempfile,zipfile
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
ZIP=ROOT/'mentra_e125_hidden_source_discovery.zip'
TESTS=[f'mentra_e{e}/test_e{e}_'+{119:'relations',120:'learned_join',121:'multihop',122:'unknown_stop',123:'evidence',124:'trust',125:'hidden_copies'}[e]+'.py' for e in range(119,126)]
def run():
 with zipfile.ZipFile(ZIP) as z:
  assert z.testzip() is None
  mf=json.loads(z.read('E125_SHA256_MANIFEST.json'))
  for item in mf['files']:
   data=z.read(item['path'])
   assert len(data)==item['size'] and hashlib.sha256(data).hexdigest()==item['sha256'],item['path']
  print('SHA256_VERIFIED',mf['file_count'],flush=True)
  with tempfile.TemporaryDirectory(prefix='E125_clean_') as td:
   z.extractall(td)
   env=dict(os.environ);env['OPENBLAS_NUM_THREADS']='1';env['OMP_NUM_THREADS']='1'
   proc=subprocess.run([sys.executable,'-m','pytest','-q']+TESTS,cwd=td,env=env,capture_output=True,text=True)
   print('TESTS',proc.stdout.strip(),flush=True)
   if proc.returncode:print(proc.stderr);raise RuntimeError('Clean test suite failed')
   sys.path.insert(0,str(Path(td)/'mentra_e125'))
   import e125_hidden_copies as E
   path=Path(td)/'mentra_e125/results/seed_1301_copy.pt'
   oldsha=hashlib.sha256(path.read_bytes()).hexdigest()
   n,ck,_=E.fit_one(1301,350,1600,500)
   newsha=hashlib.sha256(path.read_bytes()).hexdigest()
   assert oldsha==newsha,'Re-training fingerprint/file changed'
   print('RETRAIN_SEED1301',ck['fingerprint'],'MATCHED_SHA',oldsha,flush=True)
   # Repeat parent hash check by independent fresh E124 file SHA.
   parent=Path(td)/'mentra_e124/results/seed_1301_trust.pt'
   old_hash=hashlib.sha256(parent.read_bytes()).hexdigest()
   import e124_trust as T
   parent_net,parent_ck=T.load(1301)
   assert old_hash==hashlib.sha256(parent.read_bytes()).hexdigest()
   print('FROZEN_E124',parent_ck['fingerprint'],old_hash,flush=True)
 print('CLEAN_EXTRACTION_PASS',flush=True)
if __name__=='__main__':run()