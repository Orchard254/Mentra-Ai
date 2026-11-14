"""Reruns all three primary models to fresh directory then compares output bytes.
Execute from E138 directory: python verify_repro.py.  Does not alter original weights.
"""
from pathlib import Path
import hashlib, json, subprocess, sys
D=Path(__file__).resolve().parent
REPRO=D/'_reproduce';REPRO.mkdir(exist_ok=True)
cmd=[sys.executable,str(D/'e138.py'),'--steps','800','--seeds','17','29','41','--out',str(REPRO)]
r=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,cwd=D,check=True)
(REPRO/'RUN.log').write_text(r.stdout)
files=['neural_17.pt','neural_29.pt','neural_41.pt','RESULTS.json','SUMMARY.json']
checks=[]
for f in files:
    a=hashlib.sha256((D/f).read_bytes()).hexdigest()
    b=hashlib.sha256((REPRO/f).read_bytes()).hexdigest()
    checks.append({'path':f,'sha_original':a,'sha_reproduced':b,'match':a==b})
report={'exact_matches':sum(x['match'] for x in checks),'total':len(checks),'checks':checks}
(D/'REPRO_AUDIT.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
if report['exact_matches']!=len(files):raise SystemExit('NOT FULLY REPRODUCIBLE')