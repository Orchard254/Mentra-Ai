"""Reproducible E124 archive: byte-for-byte inherited E123 ZIP members + E124."""
from pathlib import Path
import json,hashlib,zipfile
ROOT=Path(__file__).resolve().parent.parent
HERE=Path(__file__).resolve().parent
PARENT=ROOT/'mentra_e123_evidence_stopping.zip'
OUT=ROOT/'mentra_e124_source_reliability.zip'
EXCLUDE={'.pytest_cache','__pycache__','.git'}
def candidates():
 return sorted(p for p in HERE.rglob('*') if p.is_file() and not any(part in EXCLUDE for part in p.relative_to(HERE).parts) and p.suffix not in ('.pyc',) and p.name not in ('archive_summary.json','CLEAN_VERIFY_FINAL.log'))
def sha(x):return hashlib.sha256(x).hexdigest()
def build():
 prior=[];new=[]
 with zipfile.ZipFile(PARENT,'r') as zin:
  for obj in zin.infolist():
   if obj.is_dir():continue
   b=zin.read(obj.filename)
   prior.append((obj.filename,b))
 for p in candidates():new.append((f'mentra_e124/{p.relative_to(HERE).as_posix()}',p.read_bytes()))
 all_entries=prior+new
 if len(set(path for path,data in all_entries))!=len(all_entries):raise AssertionError('duplicate file path')
 manifest=dict(experiment='E124',parent='E123 exact ZIP members',file_count=len(all_entries),files=[dict(path=path,size=len(data),sha256=sha(data)) for path,data in all_entries])
 manifest_b=json.dumps(manifest,indent=2).encode()
 with zipfile.ZipFile(OUT,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=7) as z:
  z.writestr('E124_SHA256_MANIFEST.json',manifest_b)
  for path,data in all_entries:z.writestr(path,data)
 with zipfile.ZipFile(OUT) as z:
  m=json.loads(z.read('E124_SHA256_MANIFEST.json'))
  verified=0
  for f in m['files']:
   content=z.read(f['path'])
   assert sha(content)==f['sha256'] and len(content)==f['size']
   verified+=1
 print(json.dumps(dict(archive=str(OUT),size=OUT.stat().st_size,old_files=len(prior),new_files=len(new),verified=verified,manifest_sha=sha(manifest_b)),indent=2))
 (HERE/'results'/'archive_summary.json').write_text(json.dumps(dict(size=OUT.stat().st_size,inherited_members=len(prior),e124_members=len(new),verified_entries=verified,manifest_sha=sha(manifest_b)),indent=2))
 return OUT
if __name__=='__main__':build()