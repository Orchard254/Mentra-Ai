"""Recreate A/B/C training from clean imported parent checkpoint copies; never alter originals."""
import shutil,subprocess,hashlib,json,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parent
logs=[]
with tempfile.TemporaryDirectory(prefix='e133_clean_') as td:
 P=Path(td)
 (P/'e132_parent').mkdir()
 for x in (ROOT/'e132_parent').iterdir():
  if x.is_file():shutil.copy2(x,P/'e132_parent'/x.name)
 for name in ('e133_debug_retrain.py','e133_direct_label_control.py'):
  shutil.copy2(ROOT/name,P/name)
 run=subprocess.run(['python','e133_debug_retrain.py'],cwd=P,text=True,capture_output=True)
 logs.append('A/B return code '+str(run.returncode));logs.append(run.stdout[-4500:]);logs.append(run.stderr[-1500:])
 if run.returncode!=0:raise RuntimeError(run.stderr)
 runC=subprocess.run(['python','e133_direct_label_control.py'],cwd=P,text=True,capture_output=True)
 logs.append('C return code '+str(runC.returncode));logs.append(runC.stdout[-2000:]);logs.append(runC.stderr[-1000:])
 if runC.returncode!=0:raise RuntimeError(runC.stderr)
 for name in ('SUMMARY.json','RESULTS.json','DIRECT_LABEL_CONTROL.json'):
  a=ROOT/name;b=P/name
  # Results JSON contains checkpoint SHA which should be reproducible; if PyTorch save differs, report.
  same=hashlib.sha256(a.read_bytes()).digest()==hashlib.sha256(b.read_bytes()).digest()
  logs.append(name+' byte match '+str(same))
  if not same:raise AssertionError('Result differed '+name)
 for seed in (1301,1302,1303):
  for arm in 'ABC':
   name=f'seed_{seed}_arm_{arm}.pt'
   same=hashlib.sha256((ROOT/name).read_bytes()).digest()==hashlib.sha256((P/name).read_bytes()).digest()
   logs.append(name+' same checkpoint bytes '+str(same))
   if not same:raise AssertionError('model differed '+name)
 for x in (ROOT/'e132_parent').iterdir():
  if x.name.startswith('seed_'):
   assert hashlib.sha256(x.read_bytes()).digest()==hashlib.sha256((P/'e132_parent'/x.name).read_bytes()).digest()
 logs.append('All parent checkpoint files unchanged')
(ROOT/'VERIFY_REPRO.log').write_text('\n'.join(logs)+'\n')
print('\n'.join(logs[-15:]))