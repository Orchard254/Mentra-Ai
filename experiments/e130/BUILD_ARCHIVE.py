"""Pack E130 together with the exact, SHA-verified inherited E129 content.

Uses only explicitly named, verified original user-provided archive files plus
E130 experiment output. No prior checkpoint or source is rewritten.
"""
from pathlib import Path
import hashlib,json,zipfile,sys
ROOT=Path(__file__).resolve().parent.parent
NEW=ROOT/'e130';INHERITED=ROOT/'work'
OUT=ROOT.parent/'mentra_e130_authentic_feedback.zip'
FILES=['PROTOCOL.md','REPORT.md','RESULTS_SUMMARY.json','BUILD_ARCHIVE.py','e130_authentic.py','test_e130_authentic.py',
       'training.log','TEST.log','CLEAN_RETRAIN.log','results/RESULTS.json']
for seed in (1301,1302,1303):
    FILES += [f'results/seed_{seed}_feedback.pt',f'results/seed_{seed}_results.json']

def digest(b):return hashlib.sha256(b).hexdigest()

def main():
    manifest=json.loads((INHERITED/'E129_SHA256_MANIFEST.json').read_text())
    assert len(manifest['files'])==581
    extras={}
    original_manifest=(INHERITED/'E129_SHA256_MANIFEST.json').read_bytes()
    with zipfile.ZipFile(OUT,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for path,expected in sorted(manifest['files'].items()):
            payload=(INHERITED/path).read_bytes()
            assert digest(payload)==expected,path
            name='work/'+path
            z.writestr(name,payload);extras[name]=digest(payload)
        z.writestr('work/E129_SHA256_MANIFEST.json',original_manifest)
        extras['work/E129_SHA256_MANIFEST.json']=digest(original_manifest)
        for path in FILES:
            payload=(NEW/path).read_bytes()
            z.writestr('e130/'+path,payload);extras['e130/'+path]=digest(payload)
        m={'experiment':'E130 authentic E129 feedback','schema':'e130-archive-sha256-v1','n_files':len(extras),'files':extras,
           'note':'All inherited E129 content copied byte-identically; E130 child checkpoint binaries included.'}
        z.writestr('E130_SHA256_MANIFEST.json',json.dumps(m,indent=2,sort_keys=True))
    with zipfile.ZipFile(OUT) as z:
        saved=json.loads(z.read('E130_SHA256_MANIFEST.json'))
        assert saved['n_files']==len(saved['files'])
        assert len(z.namelist())==len(saved['files'])+1
        for path,h in saved['files'].items():
            assert digest(z.read(path))==h,path
    print('BUNDLE',OUT,'size',OUT.stat().st_size,'digest_count',len(extras),'sha256',digest(OUT.read_bytes()))
    return OUT
if __name__=='__main__':main()