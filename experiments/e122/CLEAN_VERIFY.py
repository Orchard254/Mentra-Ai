"""Verify ZIP integrity, actual inherited pytest tests, and seed1301 deterministic retrain."""
from pathlib import Path
import zipfile,tempfile,json,hashlib,subprocess,sys,os
ROOT=Path(__file__).resolve().parent.parent
ZIP=ROOT/'mentra_e122_learned_stop_and_abstain.zip'
with zipfile.ZipFile(ZIP) as zipfileobj:
    records=json.loads(zipfileobj.read('E122_SHA256_MANIFEST.json'))
    assert len(records)==len(zipfileobj.namelist())-1
    assert all(hashlib.sha256(zipfileobj.read(name)).hexdigest()==digest for name,digest in records.items())
    print('SHA256_VERIFIED',len(records),flush=True)
with tempfile.TemporaryDirectory(prefix='e122_clean_') as tmp:
    folder=Path(tmp)
    with zipfile.ZipFile(ZIP) as obj:obj.extractall(folder)
    env=os.environ.copy();env['PYTHONPATH']=':'.join(str(folder/('mentra_e'+str(n))) for n in (119,120,121,122))
    env.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    cmds=[[sys.executable,'-m','pytest','-q',*(str(folder/('mentra_e'+str(n))/('test_e'+str(n)+('_relations.py' if n==119 else '_learned_join.py' if n==120 else '_multihop.py' if n==121 else '_unknown_stop.py'))) for n in (119,120,121,122))],
          [sys.executable,'-c','import sys,torch;sys.path.insert(0,sys.argv[1]);from e122_unknown_stop import train_seed,fingerprint; old=torch.load(sys.argv[2],weights_only=True);s,m,p,r=train_seed(1301);assert old["fingerprint"]==r["fingerprint"];print("RETRAIN_EXACT",r["fingerprint"],r["checkpoint_step"])',str(folder/'mentra_e122'),str(folder/'mentra_e122'/'results'/'seed_1301_stop.pt')]]
    for cmd in cmds:
        v=subprocess.run(cmd,cwd=folder,env=env,capture_output=True,text=True,timeout=240)
        print(v.stdout.strip(),flush=True)
        if v.returncode:print(v.stderr,file=sys.stderr);raise RuntimeError('verification failed '+str(cmd[0]))
print('CLEAN_VERIFY_SUCCESS')