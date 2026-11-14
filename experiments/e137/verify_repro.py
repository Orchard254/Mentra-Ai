"""Clean, deterministic two-run reproduction of E137 artifacts; research audit."""
from pathlib import Path
import hashlib, json, os, shutil, subprocess, sys, tempfile
ROOT=Path(__file__).resolve().parent
SCRIPTS=['e137.py','posthoc_prune.py','style_stress.py','test_e137.py']
RESULTS=['SUMMARY.json','RESULTS.json','POSTHOC_RESULTS.json','POSTHOC_SUMMARY.json','STYLE_STRESS_RESULTS.json','STYLE_STRESS_SUMMARY.json']
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def one(dst):
 dst.mkdir(parents=True,exist_ok=True)
 for s in SCRIPTS:shutil.copyfile(ROOT/s,dst/s)
 env=dict(os.environ,PYTHONHASHSEED='0')
 commands=[[sys.executable,'e137.py'],[sys.executable,'posthoc_prune.py'],[sys.executable,'style_stress.py'],[sys.executable,'-m','pytest','-q','test_e137.py']]
 for cmd in commands:
  p=subprocess.run(cmd,cwd=dst,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,check=True)
  print(' '.join(cmd),'\n',p.stdout[:1000])
 return {n:digest(dst/n) for n in RESULTS}

with tempfile.TemporaryDirectory(prefix='e137_clean_') as tmp:
 a=one(Path(tmp)/'a');b=one(Path(tmp)/'b')
 assert a==b,'Two clean deterministic runs differ'
 outputs={'all_reproduced':True,'count':len(a),'shas':a}
 print(json.dumps(outputs,indent=2))
 (ROOT/'REPRO_AUDIT.json').write_text(json.dumps(outputs,indent=2))