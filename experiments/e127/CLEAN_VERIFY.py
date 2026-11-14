"""Independent extraction: verify all SHA256 + run inherited E119–E127 targeted tests."""
from pathlib import Path
import hashlib,json,zipfile,subprocess,sys,os,torch
ROOT=Path(__file__).resolve().parent.parent
ARCH=ROOT/'mentra_e127_delayed_copying_stress.zip'
TARGET=ROOT/'mentra_e127_fresh_extract'
TARGET.mkdir(parents=True,exist_ok=True)
with zipfile.ZipFile(ARCH) as z:
    assert z.testzip() is None
    z.extractall(TARGET)
    manifest=json.loads(z.read('E127_SHA256_MANIFEST.json'))
checks=manifest['files']
for rec in checks:
    f=TARGET/rec['path']
    assert len(f.read_bytes())==rec['size']
    assert hashlib.sha256(f.read_bytes()).hexdigest()==rec['sha256'],rec['path']
print('CLEAN_SHA256_VERIFIED',len(checks),flush=True)
tests=[str(TARGET/f'mentra_e{i}'/t) for i,t in [(119,'test_e119_relations.py'),(120,'test_e120_learned_join.py'),
 (121,'test_e121_multihop.py'),(122,'test_e122_unknown_stop.py'),(123,'test_e123_evidence.py'),
 (124,'test_e124_trust.py'),(125,'test_e125_hidden_copies.py'),(126,'test_e126_unsupervised.py'),
 (127,'test_e127_temporal.py')]]
cmd=[sys.executable,'-m','pytest','-q',*tests]
proc=subprocess.run(cmd,cwd=TARGET,env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'),capture_output=True,text=True)
print(proc.stdout,proc.stderr,flush=True)
assert proc.returncode==0
assert '111 passed' in proc.stdout
# E127 deterministic new-checkpoint reproducibility in clean *unexposed* extraction.
p=TARGET/'mentra_e127'/'results'/'seed_1301_temporal.pt'
original=hashlib.sha256(p.read_bytes()).hexdigest()
sys.path[:0]=[str(TARGET/'mentra_e127'),str(TARGET/'mentra_e126')]
import e127_temporal as E
m,ck=E.fit(1301)
assert hashlib.sha256(p.read_bytes()).hexdigest()==original
assert ck['fingerprint']=='afa6863832c92ae7000b31f0ffb8305ed72ae7502b897fe9eac066fccf1143ab'
print('E127_RETRAIN_SEED1301_EXACT_SHA256',original,flush=True)
# Ensure frozen E126 parent original byte copy preserved via SHA in manifest
for stage,seed,pattern in [('e126',1301,'unsupervised'),('e125',1301,'copy'),('e124',1301,'trust')]:
    name=f'mentra_{stage}/results/seed_{seed}_{pattern}.pt'
    item=next(x for x in checks if x['path']==name)
    assert hashlib.sha256((TARGET/name).read_bytes()).hexdigest()==item['sha256']
print('E127_CLEAN_VERIFY_PASS')