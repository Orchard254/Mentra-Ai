"""Build the self-contained E117 research archive from the exact E116 lineage.
This script requires the E116 clean-extracted archive stage next to E117.
No external downloads or regenerated parent checkpoints are permitted.
"""
from pathlib import Path
import hashlib,json,shutil,zipfile
ROOT=Path(__file__).resolve().parent.parent
SRC=ROOT/'mentra_e116_archive_stage'
DEST=ROOT/'mentra_e117_archive_stage'
TARGET=ROOT/'mentra_e117_frozen_real_error_correction.zip'
assert (SRC/'E116_SHA256_MANIFEST.json').exists(), 'Need exact E116 extracted archive, not new initialized parents'
if DEST.exists():shutil.rmtree(DEST)
shutil.copytree(SRC,DEST,ignore=shutil.ignore_patterns('__pycache__','.pytest_cache','*.pyc'))
shutil.copytree(ROOT/'mentra_e117',DEST/'mentra_e117',ignore=shutil.ignore_patterns('__pycache__','.pytest_cache','*.pyc','smoke_test_never_promote.pt'))
manifest={}
for f in sorted(DEST.rglob('*')):
    if f.is_file() and f.name!='E117_SHA256_MANIFEST.json':
        manifest[f.relative_to(DEST).as_posix()]=hashlib.sha256(f.read_bytes()).hexdigest()
(DEST/'E117_SHA256_MANIFEST.json').write_text(json.dumps(manifest,indent=2))
with zipfile.ZipFile(TARGET,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
    for f in sorted(DEST.rglob('*')):
        if f.is_file():z.write(f,f.relative_to(DEST))
print('archive',TARGET,'bytes',TARGET.stat().st_size,'sha256entries',len(manifest))