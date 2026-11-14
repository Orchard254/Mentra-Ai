"""Build complete E128 research ZIP atop exact E127 parent archive, with SHA256."""
from __future__ import annotations
import hashlib,json,zipfile
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
PARENT=ROOT/'mentra_e127_delayed_copying_stress.zip'
OUT=ROOT/'mentra_e128_randomized_causal_probes.zip'
MAN='E128_SHA256_MANIFEST.json'

def build():
    assert PARENT.is_file(),PARENT
    assert HERE.joinpath('results','seed_1303_intervention.pt').is_file()
    checks={}
    with zipfile.ZipFile(PARENT) as src,zipfile.ZipFile(OUT,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6,allowZip64=True) as dst:
        names=set()
        for info in src.infolist():
            if info.is_dir():continue
            data=src.read(info.filename)
            assert info.filename not in names
            names.add(info.filename)
            dst.writestr(info.filename,data,compress_type=zipfile.ZIP_DEFLATED,compresslevel=6)
            checks[info.filename]=hashlib.sha256(data).hexdigest()
        for path in sorted(HERE.rglob('*')):
            if not path.is_file() or any(z in path.parts for z in ('.pytest_cache','__pycache__')):continue
            arc='mentra_e128/'+str(path.relative_to(HERE)).replace('\\','/')
            assert arc not in names
            data=path.read_bytes()
            dst.writestr(arc,data,compress_type=zipfile.ZIP_DEFLATED,compresslevel=6)
            checks[arc]=hashlib.sha256(data).hexdigest()
        manifest={'parent_archive':PARENT.name,'entries':len(checks),'sha256':checks,
                  'research_only':'E106 surrogate lineage; test failures disclosed; no merges'}
        dst.writestr(MAN,json.dumps(manifest,indent=2,sort_keys=True),compress_type=zipfile.ZIP_DEFLATED)
    return len(checks)
if __name__=='__main__':
    c=build()
    print('created',OUT,'filehashes',c,'bytes',OUT.stat().st_size)