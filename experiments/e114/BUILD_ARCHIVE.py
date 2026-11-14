"""Bundle saved E114 gates with full exact prior E113 parent checkpoint archive."""
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import hashlib,json
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
parent=ROOT/'mentra_e113_cross_skill_repair.zip'
out=ROOT/'mentra_e114_learned_help_gate.zip'
if not parent.exists():raise FileNotFoundError(parent)
files=[]
for p in sorted(HERE.rglob('*')):
    if not p.is_file() or '__pycache__' in p.parts or '.pytest_cache' in p.parts or p.name in ('dbg.log',):continue
    if p.suffix in ('.py','.json','.md','.log','.pt','.csv','.txt'):
        files.append(p)
manifest={}
with ZipFile(out,'w',compression=ZIP_DEFLATED,compresslevel=6) as dst:
    with ZipFile(parent) as old:
        for info in old.infolist():
            if info.is_dir():continue
            data=old.read(info.filename)
            dst.writestr(info.filename,data)
            manifest[info.filename]=hashlib.sha256(data).hexdigest()
    for p in files:
        name=p.relative_to(ROOT).as_posix();data=p.read_bytes()
        if name in manifest:raise AssertionError('Duplicate file name '+name)
        dst.writestr(name,data)
        manifest[name]=hashlib.sha256(data).hexdigest()
    dst.writestr('E114_SHA256_MANIFEST.json',json.dumps(manifest,sort_keys=True,indent=2)+'\n')
print(out, 'files=',len(manifest), 'bytes=',out.stat().st_size)