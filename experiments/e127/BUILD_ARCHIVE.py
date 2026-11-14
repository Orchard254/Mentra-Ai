"""Package exact verified E126 zip plus E127 research files/checkpoints."""
from pathlib import Path
import zipfile,hashlib,json,os
ROOT=Path(__file__).resolve().parent.parent
SRC=ROOT/'mentra_e126_label_free_source_discovery.zip'
DEST=ROOT/'mentra_e127_delayed_copying_stress.zip'
HERE=Path(__file__).resolve().parent
if not SRC.exists():raise FileNotFoundError(SRC)
files={}
with zipfile.ZipFile(SRC) as prior:
    if prior.testzip() is not None:raise RuntimeError('Invalid inherited zip contents')
    for name in prior.namelist():
        if name.endswith('/'):continue
        files[name]=prior.read(name)
for p in HERE.rglob('*'):
    if not p.is_file():continue
    if any(v in ('__pycache__','.pytest_cache','.git') for v in p.parts):continue
    if p.suffix in ('.pyc','.pyo'):continue
    if p.name in ('E127_SHA256_MANIFEST.json',):continue
    files[p.relative_to(ROOT).as_posix()]=p.read_bytes()
manifest={'experiment':'E127','previous':'E126 archive retained verbatim','files':[]}
for name,contents in sorted(files.items()):
    manifest['files'].append({'path':name,'size':len(contents),'sha256':hashlib.sha256(contents).hexdigest()})
files['E127_SHA256_MANIFEST.json']=json.dumps(manifest,indent=2).encode()
with zipfile.ZipFile(DEST,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as out:
    for name,b in sorted(files.items()):out.writestr(name,b)
with zipfile.ZipFile(DEST) as z:
    assert z.testzip() is None
    for rec in manifest['files']:
        assert hashlib.sha256(z.read(rec['path'])).hexdigest()==rec['sha256']
print('ZIP_CREATED',str(DEST),'bytes',DEST.stat().st_size,'verified SHA256 entries',len(manifest['files']))