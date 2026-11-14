"""Create portable E116 ZIP with exact E115 frozen ancestors, trained E116 gates,
actual source-generated true-error features, frozen parent lineage and tests."""
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import hashlib,json,shutil
ROOT=Path(__file__).resolve().parent.parent
HERE=Path(__file__).resolve().parent
OLD=ROOT/'mentra_e115_feedback_learning.zip'
STAGE=ROOT/'mentra_e116_archive_stage'
OUTPUT=ROOT/'mentra_e116_genuine_error_learning.zip'
if not OLD.exists():raise FileNotFoundError('E115 exact archive required, do not invent parent weights')
if STAGE.exists():shutil.rmtree(STAGE)
STAGE.mkdir()
with ZipFile(OLD) as z:z.extractall(STAGE)
dest=STAGE/'mentra_e116';dest.mkdir()
files=['e116_genuine_error_detector.py','collect_seed.py','e116_run_cached.py','e116_controls.py',
       'e116_logistic_historical.py','e116_end_to_end.py','e116_predict.py','test_e116_genuine_failures.py',
       'BUILD_ARCHIVE.py','README.md','TASK.md','RESEARCH_REPORT.md','TEST.log','VERIFY.log','fit.log',
       'dictionary_words.txt','data_1301.npz','data_1302.npz','data_1303.npz',
       'natural_errors_1301.json','natural_errors_1302.json','natural_errors_1303.json']
for f in files:
 if not (HERE/f).exists():raise FileNotFoundError(f)
 shutil.copy2(HERE/f,dest/f)
src=HERE/'results';out=dest/'results';out.mkdir()
for f in src.iterdir():
 if f.is_file() and (f.suffix in ('.json','.pt','.joblib')):shutil.copy2(f,out/f.name)
manifest=[]
for f in sorted(x for x in STAGE.rglob('*') if x.is_file()):
 rel=f.relative_to(STAGE).as_posix()
 manifest.append({'path':rel,'sha256':hashlib.sha256(f.read_bytes()).hexdigest(),'size':f.stat().st_size})
(STAGE/'E116_SHA256_MANIFEST.json').write_text(json.dumps({'experiment':'E116_GENUINE_ERROR_DETECTION',
           'file_count':len(manifest),'files':manifest},indent=2))
with ZipFile(OUTPUT,'w',ZIP_DEFLATED,compresslevel=6) as z:
 for f in sorted(x for x in STAGE.rglob('*') if x.is_file()):
  z.write(f,f.relative_to(STAGE).as_posix())
print(json.dumps({'archive':str(OUTPUT),'bytes':OUTPUT.stat().st_size,'verified_files':len(manifest),
  'old_ancestral_archive':str(OLD),'new_E116_files':len(files)+len(list(out.iterdir()))},indent=2))