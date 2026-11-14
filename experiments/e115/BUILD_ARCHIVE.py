"""Bundle full exact parent model archive + E115 weights and evidence, hashed."""
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import hashlib,json
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
parent=ROOT/'mentra_e114_learned_help_gate.zip'
out=ROOT/'mentra_e115_feedback_learning.zip'
if not parent.exists():raise FileNotFoundError(parent)
manifest={}
with ZipFile(out,'w',compression=ZIP_DEFLATED,compresslevel=6) as dst:
    with ZipFile(parent) as old:
        for info in old.infolist():
            if info.is_dir():continue
            data=old.read(info.filename)
            dst.writestr(info.filename,data)
            manifest[info.filename]=hashlib.sha256(data).hexdigest()
    for p in sorted(HERE.rglob('*')):
        if not p.is_file() or '__pycache__' in p.parts or '.pytest_cache' in p.parts:continue
        if p.name in ('explore.py','summary_stdout.log','dbg.log'):continue
        if p.suffix not in ('.py','.json','.md','.log','.pt','.csv','.txt'):continue
        name=p.relative_to(ROOT).as_posix();data=p.read_bytes()
        assert name not in manifest,name
        dst.writestr(name,data);manifest[name]=hashlib.sha256(data).hexdigest()
    dst.writestr('E115_SHA256_MANIFEST.json',json.dumps(manifest,indent=2,sort_keys=True)+'\n')
print(f'ARCHIVE={out} FILES={len(manifest)} BYTES={out.stat().st_size}')