"""Build the E129 full reproducibility artifact including all authentic E106–E128 checkpoints.
Zip manifest hashes every included file other than the manifest itself.
"""
from pathlib import Path
import hashlib,json,zipfile
ROOT=Path(__file__).resolve().parent.parent
OUT=Path('/mnt/data/mentra_e129_calibrated_abstention.zip')
FILES=[]
for f in sorted(ROOT.rglob('*')):
    if not f.is_file():continue
    rel=f.relative_to(ROOT)
    if any(x in ('__pycache__','.pytest_cache','.git') for x in rel.parts):continue
    if f.name=='E129_SHA256_MANIFEST.json':continue
    FILES.append((str(rel),f))
manifest={'experiment':'E129','schema':'SHA256 every ordinary archive file, excluding manifest itself',
          'n_files':len(FILES),'files':{name:hashlib.sha256(f.read_bytes()).hexdigest() for name,f in FILES}}
mani=json.dumps(manifest,indent=2,sort_keys=True).encode()
with zipfile.ZipFile(OUT,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
    for rel,p in FILES:z.write(p,rel)
    z.writestr('E129_SHA256_MANIFEST.json',mani)
print('ARCHIVE',OUT,'size',OUT.stat().st_size,'file_digests',len(FILES),'members',len(FILES)+1)