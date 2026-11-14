"""Exact E121 parent binary checkpoint archive + new E122 trained heads and evidence."""
from pathlib import Path
import os,hashlib,json,zipfile
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
PARENT=ROOT/'mentra_e121_multihop_learning.zip'
OUTPUT=ROOT/'mentra_e122_learned_stop_and_abstain.zip'

def included(f):
    rel=f.relative_to(HERE)
    if not f.is_file():return False
    if any(p in ('__pycache__','.pytest_cache') for p in rel.parts):return False
    if f.suffix not in ('.py','.md','.json','.log','.pt'):return False
    return True

def build():
    if not PARENT.is_file():raise FileNotFoundError(PARENT)
    checks={}
    with zipfile.ZipFile(PARENT) as inherited,zipfile.ZipFile(OUTPUT,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6,allowZip64=True) as out:
        for info in inherited.infolist():
            if info.is_dir():continue
            data=inherited.read(info.filename)
            if info.filename in checks:raise ValueError('duplicate parent archive entry')
            out.writestr(info.filename,data);checks[info.filename]=hashlib.sha256(data).hexdigest()
        for f in sorted(HERE.rglob('*')):
            if not included(f):continue
            name='mentra_e122/'+str(f.relative_to(HERE)).replace(os.sep,'/')
            if name in checks:raise ValueError('duplicate '+name)
            data=f.read_bytes();out.writestr(name,data)
            checks[name]=hashlib.sha256(data).hexdigest()
        out.writestr('E122_SHA256_MANIFEST.json',json.dumps(checks,indent=2))
    with zipfile.ZipFile(OUTPUT) as archive:
        actual=json.loads(archive.read('E122_SHA256_MANIFEST.json'))
        assert len(actual)==len(archive.namelist())-1
        assert all(hashlib.sha256(archive.read(k)).hexdigest()==v for k,v in actual.items())
    print(json.dumps({'archive':str(OUTPUT),'bytes':OUTPUT.stat().st_size,'sha256_verified':len(checks)},indent=2))
    return len(checks)
if __name__=='__main__':build()