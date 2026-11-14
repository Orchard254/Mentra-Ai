"""Build self-contained E125 ZIP from verified E124 archive + new research files.
Never rewrite, re-train or mutate old checkpoint files.
"""
from __future__ import annotations
import json,hashlib,zipfile
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
PARENT=ROOT/'mentra_e124_source_reliability.zip'
OUT=ROOT/'mentra_e125_hidden_source_discovery.zip'
EXCLUDE={'__pycache__','.pytest_cache'}

def main():
  members={}
  with zipfile.ZipFile(PARENT) as source:
    bad=source.testzip();assert bad is None, f'Bad inherited archive {bad}'
    names=source.namelist();assert 'E124_SHA256_MANIFEST.json' in names
    old=json.loads(source.read('E124_SHA256_MANIFEST.json'))
    assert len(old['files'])==423
    for entry in old['files']:
      b=source.read(entry['path']);assert hashlib.sha256(b).hexdigest()==entry['sha256']
    for name in names:
      if name.endswith('/'):continue
      if name in members:raise ValueError('Duplicate '+name)
      members[name]=source.read(name)
  for p in HERE.rglob('*'):
    if not p.is_file():continue
    if any(s in EXCLUDE for s in p.parts):continue
    if p.suffix in ('.pyc','.tmp'):continue
    if p.name=='E125_SHA256_MANIFEST.json':continue
    member='mentra_e125/'+p.relative_to(HERE).as_posix()
    if member in members:raise ValueError('Duplicate '+member)
    members[member]=p.read_bytes()
  manifest={'experiment':'E125','parent':'E124 exact immutable ZIP members',
            'file_count':len(members),
            'files':[{'path':name,'size':len(content),'sha256':hashlib.sha256(content).hexdigest()}
                   for name,content in sorted(members.items())]}
  with zipfile.ZipFile(OUT,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6,allowZip64=True) as z:
    for name,content in sorted(members.items()):z.writestr(name,content)
    z.writestr('E125_SHA256_MANIFEST.json',json.dumps(manifest,indent=2))
  with zipfile.ZipFile(OUT) as z:
    assert z.testzip() is None
    digest=json.loads(z.read('E125_SHA256_MANIFEST.json'))
    assert digest['file_count']==len(members)
    assert all(hashlib.sha256(z.read(q['path'])).hexdigest()==q['sha256'] for q in digest['files'])
  print('BUILT',OUT,'files_verified',len(members),'bytes',OUT.stat().st_size)
  return OUT
if __name__=='__main__':main()