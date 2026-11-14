"""Build complete E119 standalone ZIP including all saved real E118 ancestors."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import hashlib,json,shutil,os
ROOT=Path(__file__).resolve().parent.parent
prior=ROOT/'mentra_e118_contextual_correction.zip'
assert prior.is_file(),'Need the exact E118 ancestor archive'
stage=ROOT/'mentra_e119_archive_stage'
if stage.exists():shutil.rmtree(stage)
stage.mkdir()
with ZipFile(prior) as z:z.extractall(stage)
shutil.copytree(ROOT/'mentra_e119',stage/'mentra_e119',ignore=shutil.ignore_patterns('__pycache__','.pytest_cache','*.pyc','*.pkl'))
assert (stage/'mentra_e118'/'results'/'seed_1301'/'context_only.pt').is_file()
manifest={}
for file in sorted(stage.rglob('*')):
    if file.is_file() and file.name!='E119_SHA256_MANIFEST.json':
        manifest[str(file.relative_to(stage))]=hashlib.sha256(file.read_bytes()).hexdigest()
(stage/'E119_SHA256_MANIFEST.json').write_text(json.dumps(manifest,indent=2))
out=ROOT/'mentra_e119_relational_transfer.zip'
with ZipFile(out,'w',ZIP_DEFLATED,compresslevel=6) as z:
    for f in sorted(stage.rglob('*')):
        if f.is_file():z.write(f,str(f.relative_to(stage)))
print(json.dumps({'archive':str(out),'bytes':out.stat().st_size,'file_hashes':len(manifest)},indent=2))