"""Rebuild original-parent-inclusive E131 research distribution."""
import hashlib,json,pathlib,zipfile
root=pathlib.Path(__file__).resolve().parents[1]
parent=root/'mentra_e130_authentic_feedback.zip'
files={}
for p in sorted((root/'e131').rglob('*')):
    if p.is_file() and '__pycache__' not in p.parts and '.pytest_cache' not in p.parts:
        files[p.relative_to(root).as_posix()]=p
files['mentra_e130_authentic_feedback.zip']=parent
hashes={name:hashlib.sha256(p.read_bytes()).hexdigest() for name,p in files.items()}
manifest={'experiment':'E131','n_files':len(hashes),'files':hashes,'note':'Includes the complete original E130+E129 parent-lineage ZIP as a nested archive, and new E131 source/checkpoints. Does not certify scientific validity.'}
(root/'E131_SHA256_MANIFEST.json').write_text(json.dumps(manifest,indent=2)+'\n')
archive=root.parent/'mentra_e131_retention_aware.zip'
with zipfile.ZipFile(archive,'w') as z:
    for name,p in files.items():
        compression=zipfile.ZIP_STORED if name.endswith('.zip') else zipfile.ZIP_DEFLATED
        z.write(p,name,compress_type=compression,compresslevel=6)
    z.write(root/'E131_SHA256_MANIFEST.json','E131_SHA256_MANIFEST.json')
print('Archive:',archive,'size:',archive.stat().st_size,'manifest entries:',len(hashes))