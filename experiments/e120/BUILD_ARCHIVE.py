"""Create a self-contained E120 package, preserving the E119 model lineage.

The E119 ZIP is read-only. Manifest entries cover every archived file except
E120's manifest itself. Does not run training or alter old checkpoint weights.
"""
from __future__ import annotations
import hashlib,json,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent
PARENT_ZIP=ROOT/'mentra_e119_relational_transfer.zip'
OUT=ROOT/'mentra_e120_learned_composition.zip'
HERE=ROOT/'mentra_e120'
NAMES=('e120_learned_join.py','e120_controls.py','e120_case_audit.py','e120_predict.py',
       'test_e120_learned_join.py','BUILD_ARCHIVE.py','CLEAN_VERIFY.py',
       'README.md','TASK.md','RESEARCH_REPORT.md','INITIAL.log','TRAIN.log',
       'CONTROLS.log','CASE_AUDIT.log','TEST.log','COMBINED_TEST.log','CLEAN_VERIFY.log',
       'results/summary.json','results/ablations.json','results/case_audit.jsonl')
for seed in (1301,1302,1303):
    NAMES+=(f'results/seed_{seed}/learned_composer.pt',f'results/seed_{seed}/report.json')

def hash_bytes(b):return hashlib.sha256(b).hexdigest()

def build():
    assert OUT!=PARENT_ZIP and PARENT_ZIP.is_file()
    records={}
    with zipfile.ZipFile(PARENT_ZIP,'r') as src,zipfile.ZipFile(OUT,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as dst:
        for info in src.infolist():
            if info.is_dir():continue
            body=src.read(info.filename)
            assert info.filename not in records
            dst.writestr(info,body)
            records[info.filename]=hash_bytes(body)
        for item in NAMES:
            path=HERE/item
            assert path.is_file(),path
            name='mentra_e120/'+item
            body=path.read_bytes()
            assert name not in records
            dst.writestr(name,body)
            records[name]=hash_bytes(body)
        manifest=dict(experiment='E120_LEARNED_COMPOSITION_RESEARCH_ONLY',
                      source_archive_sha256=hash_bytes(PARENT_ZIP.read_bytes()),
                      source_archive_files=len(src.namelist()),
                      file_sha256=dict(sorted(records.items())),
                      caveat='Manifest excludes itself; inherited E119 and earlier checkpoints unchanged. Not native E105 student.')
        dst.writestr('E120_SHA256_MANIFEST.json',json.dumps(manifest,indent=2)+'\n')
    with zipfile.ZipFile(OUT) as f:
        assert f.testzip() is None
        assert set(f.namelist())==set(records)|{'E120_SHA256_MANIFEST.json'}
    print(json.dumps(dict(archive=str(OUT),bytes=OUT.stat().st_size,
                          entries=len(records),source_archive_sha256=manifest['source_archive_sha256']),indent=2))
    return OUT

if __name__=='__main__':build()