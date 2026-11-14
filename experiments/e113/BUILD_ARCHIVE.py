"""Build reproducible E113 ZIP without altering historical checkpoint bytes."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import json,hashlib

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
PARENT=ROOT/'mentra_e112_frozen_missing_letters.zip'
DEST=ROOT/'mentra_e113_cross_skill_repair.zip'
SOURCES=['e113_cross_skill_repair.py','e113_confirmation.py','e113_predict.py',
 'test_e113_cross_skill.py','README.md','TASK.md','RESEARCH_REPORT.md',
 'results_summary.json','report.json','confirmation.json','TEST.log','BUILD_ARCHIVE.py']
sha=lambda b:hashlib.sha256(b).hexdigest()
with ZipFile(PARENT) as z:
    existing={k:z.read(k) for k in z.namelist() if not k.endswith('/')}
    old=json.loads(existing['E112_SHA256_MANIFEST.json'])
    for path,meta in old['files'].items():
        assert len(existing[path])==meta['bytes'] and sha(existing[path])==meta['sha256'],path
    assert len(old['files'])==97
for name in SOURCES:
    existing['mentra_e113/'+name]=(HERE/name).read_bytes()
    assert 'mentra_e113/'+name in existing
manifest={'experiment':'E113','provenance':'E112 prior archive exact byte copies; NO new weights',
          'parent_archive_sha256':sha(PARENT.read_bytes()),
          'files':{p:{'sha256':sha(data),'bytes':len(data)} for p,data in sorted(existing.items())}}
manifest['file_count']=len(existing)
with ZipFile(DEST,'w',compression=ZIP_DEFLATED,compresslevel=6) as z:
    for p,content in sorted(existing.items()):z.writestr(p,content)
    z.writestr('E113_SHA256_MANIFEST.json',json.dumps(manifest,indent=2))
with ZipFile(DEST) as z:
    read=json.loads(z.read('E113_SHA256_MANIFEST.json'))
    assert len(read['files'])==len(existing)
    for p,item in read['files'].items():
        content=z.read(p)
        assert sha(content)==item['sha256'] and len(content)==item['bytes']
print('BUILT',DEST,'bytes',DEST.stat().st_size,'sha entries',len(existing),'E112 verified',len(old['files']))