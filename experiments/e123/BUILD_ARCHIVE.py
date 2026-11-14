"""Build standalone E123 ZIP from the genuine prior E122 archived lineage."""
from pathlib import Path
import shutil,zipfile,json,hashlib
ROOT=Path(__file__).resolve().parent.parent
HERE=ROOT/'mentra_e123'
STAGE=ROOT/'mentra_e123_archive_stage'
OUTPUT=ROOT/'mentra_e123_evidence_stopping.zip'
PARENT=ROOT/'mentra_e122_learned_stop_and_abstain.zip'
assert PARENT.exists()
if STAGE.exists():shutil.rmtree(STAGE)
STAGE.mkdir()
with zipfile.ZipFile(PARENT) as z:z.extractall(STAGE)
files=[]
for p in HERE.rglob('*'):
    if not p.is_file() or '__pycache__' in p.parts or '.pytest_cache' in p.parts or p.suffix in {'.pyc','.exit'} or p.name in {'RUN.log','EVAL.log'}:continue
    target=STAGE/'mentra_e123'/p.relative_to(HERE)
    target.parent.mkdir(parents=True,exist_ok=True)
    shutil.copy2(p,target)
for p in sorted(STAGE.rglob('*')):
    if p.is_file() and p.name!='E123_SHA256_MANIFEST.json':
        files.append({'path':p.relative_to(STAGE).as_posix(),'size':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()})
manifest={'experiment':'E123','file_count':len(files),'files':files,'archive_contents_are_complete':True,
          'parent_zip_sha256':hashlib.sha256(PARENT.read_bytes()).hexdigest()}
(STAGE/'E123_SHA256_MANIFEST.json').write_text(json.dumps(manifest,indent=2))
with zipfile.ZipFile(OUTPUT,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
    for p in STAGE.rglob('*'):
        if p.is_file():z.write(p,p.relative_to(STAGE).as_posix())
print('E123_ZIP',OUTPUT,'bytes',OUTPUT.stat().st_size,'SHA256_FILES',len(files))