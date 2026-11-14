"""Verify complete ZIP and exact inherited weight binaries, without extract trust."""
from __future__ import annotations
import hashlib,json,sys,zipfile
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
OUT=Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'mentra_e128_randomized_causal_probes.zip'
with zipfile.ZipFile(OUT) as z:
    listed=z.namelist();assert len(set(listed))==len(listed)
    assert all(not p.startswith('/') and '..' not in p.split('/') for p in listed)
    d=json.loads(z.read('E128_SHA256_MANIFEST.json'))
    assert d['entries']==len(listed)-1
    for name,expected in d['sha256'].items():
        assert hashlib.sha256(z.read(name)).hexdigest()==expected,name
    old=json.loads(z.read('mentra_e128/parent_checkpoint_hashes.json'))
    for path,expected in old.items():
        assert hashlib.sha256(z.read(path)).hexdigest()==expected,path
    assert len(old)==15
    print('ARCHIVE_VERIFIED',len(d['sha256']),'OLD_AND_NEW_CHECKPOINT_HASHES',len(old),'SIZE',OUT.stat().st_size)