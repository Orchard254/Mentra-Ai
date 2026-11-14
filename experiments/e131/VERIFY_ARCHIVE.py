"""Verify E131 distribution digest manifest and report ancestor archive count."""
import hashlib,json,pathlib,sys
root=pathlib.Path(sys.argv[1]).resolve() if len(sys.argv)>1 else pathlib.Path(__file__).resolve().parents[1]
manifest=json.loads((root/'E131_SHA256_MANIFEST.json').read_text())
assert len(manifest['files'])==manifest['n_files']
for name,exp in manifest['files'].items():
    file=root/name
    assert file.is_file(),f'missing {name}'
    assert hashlib.sha256(file.read_bytes()).hexdigest()==exp,f'checksum mismatch {name}'
print(f"E131 integrity: {len(manifest['files'])}/{len(manifest['files'])} SHA256 verified")