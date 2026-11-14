"""From scratch, verify archived E129 and all inherited SHA256 source/checkpoints.
Optional --full performs combined pytest and exact seed1301 retraining.
"""
from pathlib import Path
import argparse,hashlib,json,zipfile,subprocess,sys,os,shutil
DEFAULT=Path('/mnt/data/mentra_e129_calibrated_abstention.zip')
parser=argparse.ArgumentParser();parser.add_argument('--archive',type=Path,default=DEFAULT)
parser.add_argument('--destination',type=Path,default=Path('/mnt/data/mentra_e129_clean_verify'))
parser.add_argument('--full',action='store_true');args=parser.parse_args()
with zipfile.ZipFile(args.archive) as z:
    allnames=z.namelist();mani=json.loads(z.read('E129_SHA256_MANIFEST.json'))
    assert sorted(mani['files'])==sorted(set(allnames)-{'E129_SHA256_MANIFEST.json'})
    for name,expected in mani['files'].items():
        actual=hashlib.sha256(z.read(name)).hexdigest()
        if actual!=expected:raise AssertionError(f'SHA256 mismatch: {name}')
    print('VERIFIED_SHA256',len(mani['files']),'ZIP_MEMBERS',len(allnames))
    if args.full:
        if args.destination.exists():shutil.rmtree(args.destination)
        args.destination.mkdir(parents=True)
        z.extractall(args.destination)
if args.full:
    root=args.destination; env=dict(os.environ,PYTHONPATH=str(root/'mentra_e129'))
    tests=[str(root/f'mentra_e{i}/test_e{i}_{v}.py') for i,v in [(119,'relations'),(120,'learned_join'),(121,'multihop'),(122,'unknown_stop'),(123,'evidence'),(124,'trust'),(125,'hidden_copies'),(126,'unsupervised'),(127,'temporal'),(128,'intervention'),(129,'calibration')]]
    p=subprocess.run([sys.executable,'-m','pytest','-q']+tests,cwd=root,env=env,text=True,capture_output=True)
    print('TARGETED_REGRESSION',p.stdout.strip())
    if p.returncode:print(p.stderr);raise RuntimeError(f'pytest failed {p.returncode}')
    target=root/'mentra_e129/results/seed_1301_calibrator.pt'
    before=hashlib.sha256(target.read_bytes()).hexdigest()
    p=subprocess.run([sys.executable,'mentra_e129/e129_calibration.py','--seed','1301'],cwd=root,env=env,text=True,capture_output=True)
    print('RETRAIN_1301',p.stdout.strip())
    if p.returncode:print(p.stderr);raise RuntimeError(f'retrain failed {p.returncode}')
    after=hashlib.sha256(target.read_bytes()).hexdigest()
    assert before==after,(before,after)
    print('IDENTICAL_TRAINED_E129_BINARY',before)
    parent=json.loads((root/'mentra_e129/parent_checkpoint_hashes.json').read_text())
    for name,expected in parent.items():
        assert hashlib.sha256((root/name).read_bytes()).hexdigest()==expected,name
    print('FROZEN_PARENT_CHECKPOINT_BYTES_VERIFIED',len(parent))