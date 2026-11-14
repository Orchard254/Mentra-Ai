"""Check every ZIP entry against archived SHA256SUMS.txt without untrusted file extraction."""
from pathlib import Path
import hashlib,zipfile,sys
p=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent.parent/'mentra_e133_failure_first_debug.zip'
with zipfile.ZipFile(p) as z:
    manifest=z.read('mentra_e133/SHA256SUMS.txt').decode()
    lines=[x for x in manifest.splitlines() if x.strip()]
    for line in lines:
        digest,path=line.split('  ',1)
        blob=z.read('mentra_e133/'+path)
        actual=hashlib.sha256(blob).hexdigest()
        assert actual==digest,(path,digest,actual)
    print(f'PASS {len(lines)}/{len(lines)} SHA256 entries in {p.name}')