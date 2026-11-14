"""Full clean-extraction E126 integrity / inherited regression / exact retrain."""
from __future__ import annotations
import hashlib,json,os,subprocess,sys,tempfile,zipfile
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
ZIP=ROOT/'mentra_e126_label_free_source_discovery.zip'
PREFIX={119:'relations',120:'learned_join',121:'multihop',122:'unknown_stop',123:'evidence',124:'trust',125:'hidden_copies',126:'unsupervised'}
TESTS=[f'mentra_e{n}/test_e{n}_{tail}.py' for n,tail in PREFIX.items()]

def run():
    with zipfile.ZipFile(ZIP) as z:
        assert z.testzip() is None
        mf=json.loads(z.read('E126_SHA256_MANIFEST.json'))
        for item in mf['files']:
            b=z.read(item['path'])
            assert len(b)==item['size'] and hashlib.sha256(b).hexdigest()==item['sha256'],item['path']
        print('SHA256_FILES',mf['file_count'],flush=True)
        with tempfile.TemporaryDirectory(prefix='E126_clean_') as tmp:
            z.extractall(tmp)
            env=dict(os.environ,OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1')
            proc=subprocess.run([sys.executable,'-m','pytest','-q']+TESTS,cwd=tmp,env=env,capture_output=True,text=True)
            print('REGRESSION_TESTS',proc.stdout.strip(),flush=True)
            if proc.returncode:
                print('FAIL_ERR',proc.stderr,flush=True)
                raise RuntimeError('Clean E119–E126 regression tests failed')
            before=Path(tmp)/'mentra_e126/results/seed_1301_unsupervised.pt'
            prevsha=hashlib.sha256(before.read_bytes()).hexdigest()
            p125=Path(tmp)/'mentra_e125/results/seed_1301_copy.pt'
            p124=Path(tmp)/'mentra_e124/results/seed_1301_trust.pt'
            psha=(hashlib.sha256(p125.read_bytes()).hexdigest(),hashlib.sha256(p124.read_bytes()).hexdigest())
            sys.path.insert(0,str(Path(tmp)/'mentra_e126'))
            sys.path.insert(0,str(Path(tmp)/'mentra_e125'))
            sys.path.insert(0,str(Path(tmp)/'mentra_e124'))
            import e126_unsupervised as e
            m,ck=e.train_one(1301,450,1100,250)
            actual=hashlib.sha256(before.read_bytes()).hexdigest()
            assert actual==prevsha,(actual,prevsha)
            assert psha==(hashlib.sha256(p125.read_bytes()).hexdigest(),hashlib.sha256(p124.read_bytes()).hexdigest())
            print('RETRAIN_SEED1301_EXACT_SHA256',actual,'WEIGHT_FINGERPRINT',ck['fingerprint'],flush=True)
            print('FROZEN_E125_E124',psha,flush=True)
    print('E126_CLEAN_VERIFICATION_PASS',flush=True)
if __name__=='__main__':run()