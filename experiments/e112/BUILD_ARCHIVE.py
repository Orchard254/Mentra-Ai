"""Assemble E112 reproducibility archive with exact frozen ancestral bytes.

Archive contains no Git credentials, remote connector files or paid data.
"""
from __future__ import annotations
import hashlib,json,zipfile
from pathlib import Path

ROOT=Path(__file__).resolve().parent.parent
OUT=ROOT/'mentra_e112_frozen_missing_letters.zip'
PROJECT='mentra_e112'
SELECT={
    'mentra_e106':['experiment.py','results'],
    'mentra_e108':['e108_novel_to_familiar.py','novel_labeled_words.csv','familiar_evaluation_only.csv','results'],
    'mentra_e109':['e109_reverse_recovery.py','results'],
    'mentra_e110':['e110_input_output.py','results'],
    'mentra_e111':['e111_missing_word.py','e111_context_controls.py','lesson_data.py','error_selection.json','results'],
    'mentra_e112':['e112_missing_letters.py','e112_memory.py','e112_control.py','e112_prior_baseline.py',
                   'e112_aggregate.py','e112_predict.py','test_e112_missing_letters.py','BUILD_ARCHIVE.py',
                   'TASK.md','README.md','RESEARCH_REPORT.md','summary.json','TEST.log',
                   'results'],
}

def enumerate_files():
    files=[]
    for directory,entries in SELECT.items():
        for item in entries:
            p=ROOT/directory/item
            if p.is_file():files.append(p)
            elif p.is_dir():files.extend(f for f in p.rglob('*') if f.is_file() and '__pycache__' not in f.parts and '.pytest_cache' not in f.parts)
            else:raise FileNotFoundError(p)
    return sorted(set(files))

files=enumerate_files()
manifest={str(p.relative_to(ROOT)):{'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'bytes':p.stat().st_size} for p in files}
metadata={'experiment':'E112','status':'research; no accepted Academy promotion','file_count':len(files),'files':manifest}
with zipfile.ZipFile(OUT,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=7) as f:
    for p in files:f.write(p,arcname=p.relative_to(ROOT))
    f.writestr('E112_SHA256_MANIFEST.json',json.dumps(metadata,indent=2))
with zipfile.ZipFile(OUT) as z:
    for path,info in metadata['files'].items():
        assert hashlib.sha256(z.read(path)).hexdigest()==info['sha256']
    assert not z.testzip()
print(json.dumps({'archive':str(OUT),'bytes':OUT.stat().st_size,'sha256':hashlib.sha256(OUT.read_bytes()).hexdigest(),'files':len(files)}))