"""Verify reproducibility without altering stable checkpoints; local full run requested."""
import json, hashlib, subprocess, sys
from pathlib import Path
HERE=Path(__file__).resolve().parent

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
if __name__=='__main__':
    weights=sorted(HERE.glob('world*_seed*.pt'))
    before={x.name:sha(x) for x in weights}
    raw_before=sha(HERE/'RESULTS.json')
    summary_before=json.loads((HERE/'SUMMARY.json').read_text())
    run=subprocess.run([sys.executable,str(HERE/'e136_experiment.py'),'--worlds','12','--seeds','31','37','43'],
                       cwd=HERE,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
    (HERE/'REPRO_TRAIN.log').write_text(run.stdout)
    if run.returncode:raise RuntimeError('clean second full run failed: '+run.stdout[-2000:])
    after={x.name:sha(x) for x in weights}
    summary_after=json.loads((HERE/'SUMMARY.json').read_text())
    metrics_before={k:v for k,v in summary_before.items() if k!='runtime_sec'}
    metrics_after={k:v for k,v in summary_after.items() if k!='runtime_sec'}
    audit={'model_binary_hashes_match':before==after,'matched_checkpoint_count':sum(before[x]==after[x] for x in before),
           'total_checkpoints':len(before),'raw_results_sha_before':raw_before,
           'raw_results_sha_after':sha(HERE/'RESULTS.json'),
           'raw_predictions_identical':raw_before==sha(HERE/'RESULTS.json'),
           'summary_except_runtime_identical':metrics_before==metrics_after,
           'sha256_checkpoints':after}
    (HERE/'REPRO_AUDIT.json').write_text(json.dumps(audit,indent=2,sort_keys=True))
    print(json.dumps(audit,indent=2))
    assert audit['model_binary_hashes_match']
    assert audit['raw_predictions_identical']
    assert audit['summary_except_runtime_identical']