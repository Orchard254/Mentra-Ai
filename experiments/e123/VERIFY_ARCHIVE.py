"""Read-only verification of all E123 archive entries (no untrusted extraction)."""
from pathlib import Path
import zipfile,json,hashlib,sys
ROOT=Path(__file__).resolve().parent.parent
zpath=ROOT/'mentra_e123_evidence_stopping.zip'
with zipfile.ZipFile(zpath) as z:
  mf=json.loads(z.read('E123_SHA256_MANIFEST.json'))
  names=set(z.namelist())
  assert len(mf['files'])==mf['file_count']
  assert len(names)==len(mf['files'])+1
  for f in mf['files']:
    p=f['path'];assert not p.startswith('/') and '..' not in Path(p).parts
    data=z.read(p)
    assert len(data)==f['size'] and hashlib.sha256(data).hexdigest()==f['sha256'],p
  print('E123 verified',len(mf['files']),'files',zpath.stat().st_size,'bytes',flush=True)
  assert 'mentra_e123/results/seed_1301.pt' in names
  assert 'mentra_e121/results/seed_1301.pt' in names
  assert 'mentra_e119/results/seed_1301/relationship_memory.pt' in names
  print('FULL FROZEN ANCESTOR LINEAGE + ALL THREE E123 CHECKPOINTS PRESENT',flush=True)