"""Build a self-contained E126 distribution from exact verified E125 ZIP files."""
from __future__ import annotations
import hashlib,json,zipfile
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
PARENT=ROOT/'mentra_e125_hidden_source_discovery.zip'
OUT=ROOT/'mentra_e126_label_free_source_discovery.zip'
EXCLUDE={'__pycache__','.pytest_cache'}

def main():
    files={}
    with zipfile.ZipFile(PARENT) as z:
        assert z.testzip() is None
        mf=json.loads(z.read('E125_SHA256_MANIFEST.json'))
        assert mf['file_count']==449,(mf['file_count'],'parent count unexpected')
        for it in mf['files']:
            source=z.read(it['path'])
            assert len(source)==it['size']
            assert hashlib.sha256(source).hexdigest()==it['sha256']
        for name in z.namelist():
            if not name.endswith('/'):
                files[name]=z.read(name)
    for f in HERE.rglob('*'):
        if not f.is_file() or any(x in EXCLUDE for x in f.parts):continue
        if f.suffix in ('.pyc','.tmp'):continue
        name='mentra_e126/'+f.relative_to(HERE).as_posix()
        if name in files:raise ValueError(f'duplicate {name}')
        files[name]=f.read_bytes()
    manifest={'experiment':'E126_SELF_SUPERVISED_SOURCE_DEPENDENCE','parent':'Exact E125 verified ZIP members',
              'file_count':len(files),'files':[{'path':name,'size':len(b),'sha256':hashlib.sha256(b).hexdigest()} for name,b in sorted(files.items())]}
    with zipfile.ZipFile(OUT,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6,allowZip64=True) as z:
        for name,b in sorted(files.items()):z.writestr(name,b)
        z.writestr('E126_SHA256_MANIFEST.json',json.dumps(manifest,indent=2))
    with zipfile.ZipFile(OUT) as z:
        assert z.testzip() is None
        m=json.loads(z.read('E126_SHA256_MANIFEST.json'))
        assert m['file_count']==len(files)
        for it in m['files']:assert hashlib.sha256(z.read(it['path'])).hexdigest()==it['sha256']
    print('E126_ARCHIVE',OUT,'SHA256_FILES',manifest['file_count'],'ZIP_BYTES',OUT.stat().st_size,flush=True)
    return OUT
if __name__=='__main__':main()