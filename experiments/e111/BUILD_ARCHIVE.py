from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import shutil,hashlib,json,os
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
STAGE=ROOT/'mentra_e111_bundle';ZIP=ROOT/'mentra_e111_frozen_missing_word_training.zip'
if STAGE.exists():shutil.rmtree(STAGE)
STAGE.mkdir()
parents=ROOT/'mentra_e110_archive_stage'
assert parents.is_dir()
for name in ['mentra_e106','mentra_e108','mentra_e109','mentra_e110']:
 shutil.copytree(parents/name,STAGE/name,ignore=shutil.ignore_patterns('__pycache__','.pytest_cache','*.pyc'))

def ignore_files(d,files):
 return [f for f in files if f in ('__pycache__','.pytest_cache') or f.endswith(('.pyc','.pyo'))]
shutil.copytree(HERE,STAGE/'mentra_e111',ignore=ignore_files)
# Prior experiment's exact wrong-case records are included so error sampling is auditable.
for name in ('E107','E108'):
 source=ROOT/('mentra_e'+name[1:])/'results'
 dest=STAGE/'mentra_e111'/'historical_evidence'/name
 dest.mkdir(parents=True,exist_ok=True)
 for p in sorted(source.glob('source_*/report.json')):
  shutil.copy2(p,dest/(p.parent.name+'.json'))
# Check corpus and re-derive error rank using the included records.
import sys,subprocess
r=subprocess.run([sys.executable,'BUILD_EVIDENCE.py'],cwd=STAGE/'mentra_e111',capture_output=True,text=True,check=True)
assert 'blanket' in r.stdout
entries=[]
for p in sorted(STAGE.rglob('*')):
 if p.is_file():entries.append((p.relative_to(STAGE).as_posix(),hashlib.sha256(p.read_bytes()).hexdigest()))
with (STAGE/'SHA256_MANIFEST.txt').open('w') as f:
 for path,d in entries:f.write(f'{d}  {path}\n')
with ZipFile(ZIP,'w',compression=ZIP_DEFLATED,compresslevel=7) as z:
 for p in sorted(STAGE.rglob('*')):
  if p.is_file():z.write(p,p.relative_to(STAGE).as_posix())
print('ZIP',ZIP,ZIP.stat().st_size,'BYTES','MANIFEST',len(entries),'FILES')