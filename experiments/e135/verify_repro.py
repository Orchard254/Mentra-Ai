from pathlib import Path
import hashlib,json
A=Path(__file__).resolve().parent
B=A/'reproduction'
orig=json.loads((A/'RESULTS.json').read_text());rep=json.loads((B/'RESULTS.json').read_text())
checks=[]
for seed in [41,42,43]:
 for arm in ['ordered_neural','bag_neural']:
  fn=f'{arm}_seed{seed}.pt'
  a=hashlib.sha256((A/fn).read_bytes()).hexdigest();b=hashlib.sha256((B/fn).read_bytes()).hexdigest()
  assert a==b
  x=orig['runs'][str(seed)][arm].copy();y=rep['runs'][str(seed)][arm].copy()
  for k in ('history','train_seconds'):x.pop(k);y.pop(k)
  assert x==y
  checks.append({'name':fn,'sha256':a,'checkpoint_equal':True,'evaluation_equal':True})
for met in ['lexical','rules']:
 assert orig['nonneural'][met]==rep['nonneural'][met]
print(json.dumps({'checkpoints_verified':len(checks),'metrics_equal':True,'entries':checks},indent=2))
(A/'REPRO_AUDIT.json').write_text(json.dumps({'checkpoints_verified':len(checks),'metrics_equal':True,'entries':checks},indent=2))