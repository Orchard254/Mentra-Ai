"""Build E118 with authentic frozen E117 ancestors and all E118 evidence."""
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import shutil,hashlib,json,os
ROOT=Path(__file__).resolve().parent.parent
source=ROOT/'mentra_e117_frozen_real_error_correction.zip'
if not source.exists():raise FileNotFoundError('Require genuine E117 archived checkpoints')
stage=ROOT/'mentra_e118_archive_stage'
if stage.exists():shutil.rmtree(stage)
stage.mkdir()
with ZipFile(source) as z:z.extractall(stage)
folder=ROOT/'mentra_e118'
shutil.copytree(folder,stage/'mentra_e118',ignore=shutil.ignore_patterns('__pycache__','.pytest_cache','*.pyc','*.pkl'))
# Drop pickle vectorizers from distributed package: reconstruct from the
# included train-only dataset in e118_predict.py.
manifest={}
for f in sorted(stage.rglob('*')):
    if f.is_file() and f.name!='E118_SHA256_MANIFEST.json':
        manifest[str(f.relative_to(stage))]=hashlib.sha256(f.read_bytes()).hexdigest()
(stage/'E118_SHA256_MANIFEST.json').write_text(json.dumps(manifest,indent=2))
zip_path=ROOT/'mentra_e118_contextual_correction.zip'
with ZipFile(zip_path,'w',ZIP_DEFLATED,compresslevel=6) as z:
    for f in sorted(stage.rglob('*')):
        if f.is_file():z.write(f,arcname=str(f.relative_to(stage)))
print(json.dumps({'zip':str(zip_path),'size_bytes':zip_path.stat().st_size,'manifest_files':len(manifest)},indent=2))