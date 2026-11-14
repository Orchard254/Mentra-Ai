"""Package the full E120 ancestral research zip unchanged, plus E121.
No model weights are published to GitHub; they live in the owner-visible ZIP.
"""
from pathlib import Path
import zipfile,json,hashlib,os
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
PARENT=ROOT/'mentra_e120_learned_composition.zip'
OUTPUT=ROOT/'mentra_e121_multihop_learning.zip'

def should_include(p):
 rel=p.relative_to(HERE)
 if '__pycache__' in rel.parts or '.pytest_cache' in rel.parts:return False
 if p.suffix not in {'.py','.md','.json','.log','.pt'}:return False
 if rel.parts[0]=='results':
  if rel.name.endswith('_four.pt') or rel.name.endswith('_four.json') or rel.name=='summary_four.json':return False
 return True

def build():
 if not PARENT.exists():raise RuntimeError(f'Missing exact frozen parent archive {PARENT}')
 sha={}
 with zipfile.ZipFile(PARENT) as src, zipfile.ZipFile(OUTPUT,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6,allowZip64=True) as out:
  for item in src.infolist():
   if item.is_dir():continue
   data=src.read(item.filename)
   out.writestr(item.filename,data)
   sha[item.filename]=hashlib.sha256(data).hexdigest()
  for file in sorted(HERE.rglob('*')):
   if not file.is_file() or not should_include(file):continue
   name='mentra_e121/'+str(file.relative_to(HERE)).replace(os.sep,'/')
   data=file.read_bytes()
   out.writestr(name,data)
   sha[name]=hashlib.sha256(data).hexdigest()
  out.writestr('E121_SHA256_MANIFEST.json',json.dumps(sha,indent=2))
 with zipfile.ZipFile(OUTPUT) as check:
  manifest=json.loads(check.read('E121_SHA256_MANIFEST.json'))
  assert all(hashlib.sha256(check.read(k)).hexdigest()==v for k,v in manifest.items())
  assert len(manifest)==len(check.namelist())-1
 print(json.dumps(dict(zip=str(OUTPUT),bytes=OUTPUT.stat().st_size,file_digests_verified=len(sha)),indent=2))
 return len(sha)
if __name__=='__main__':build()