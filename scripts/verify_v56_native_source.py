"""Fail closed unless V46/V47 native training dependency Git blobs match lock."""
from __future__ import annotations
import argparse, json, subprocess
from pathlib import Path

LOCKED = {
 'mentra/__init__.py':'8a66cbdcfe157adf51bf0b80a1b755be72276e57',
 'mentra/tokenizer.py':'064298cd83a4a005db1e4841ffebf7396ecea820',
 'mentra/model.py':'ccd3fa1e626a4438bfa4b4417a3b61a0608731ed',
 'mentra/native_relational_chain.py':'c0a01d17c0fa1a23eeea762081b0f8932aad4616',
 'mentra/native_lora_factors.py':'c925c7f6c1eaaf6111822c2f9332a5f117693fab',
 'mentra/native_factor_sidecar.py':'0a2d90dc24689691074e65852d21c5544689c146',
 'mentra/native_intervention_factors.py':'f80c17a8bc971a841eee040618ee906492041ceb',
 'mentra/native_verifier_feedback_v46.py':'c5b718c71f11665702692fc444f6be980ea2c41d',
 'mentra/verifier_graph_v47.py':'7e5ded0e7d9dbfc9c3b1518807abfc71dcec87f8',
 'mentra/native_factor_recovery_v47.py':'ea5d1f5100cfc7543140084bfb800910dc94ef90',
 'mentra/factor_transfer.py':'b953eeca0c9bf70c76d8b9ef80d7763b781ccaa6',
 'mentra/interventional_graph.py':'15793fc1bcfa0f75a81a2a8a7904d7301facc36f',
}

def git_blob_hash(data):
    import hashlib
    return hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()

def verify(root=Path('.')):
    root=Path(root)
    checked={}
    for path,sha in sorted(LOCKED.items()):
        target=root/path
        if not target.is_file():
            raise AssertionError('MISSING_EXACT_NATIVE_DEPENDENCY: '+path)
        actual=git_blob_hash(target.read_bytes())
        if actual!=sha:
            raise AssertionError('NATIVE_BLOB_MISMATCH: '+path+' expected '+sha+' actual '+actual)
        checked[path]=actual
    return {'count':len(checked),'blobs':checked}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--repo',default='.')
    p.add_argument('--output');a=p.parse_args()
    result=verify(Path(a.repo))
    if a.output:
        out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True)
        out.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
    print(json.dumps({'result':'EXACT_LOCKED_NATIVE_BLOBS_VERIFIED','count':result['count']}))
