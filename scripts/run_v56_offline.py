"""Offline-only V56 entrypoint: verify exact native files before native training.

Usage from a COMPLETE Git checkout (Windows/Linux/macOS):
  python scripts/run_v56_offline.py --seeds 64701 64702 64703
No GitHub Actions and no automatic sealed evaluation.
"""
from __future__ import annotations
import argparse, hashlib, json, os, platform, subprocess, sys
from datetime import datetime, timezone
from pathlib import Path
from benchmark_v56_transfer_cost_dev import validate_seeds
from verify_v56_native_source import verify

ROOT=Path(__file__).resolve().parents[1]

def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def execute(args, logfile, env):
    r=subprocess.run(args,cwd=ROOT,env=env,text=True,encoding='utf-8',
                     stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                     errors='replace')
    logfile.write_text('$ '+' '.join(args)+'\n'+r.stdout,encoding='utf-8')
    if r.returncode:
        raise RuntimeError('V56_OFFLINE_STEP_FAILED: '+str(logfile)+' status='+str(r.returncode))


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--seeds',nargs='+',type=int,default=[64701,64702,64703])
    p.add_argument('--output-dir',default='artifacts/v56_offline')
    a=p.parse_args()
    validate_seeds(a.seeds)
    out=(ROOT/a.output_dir).resolve()
    if ROOT not in out.parents:
        raise ValueError('OUTPUT_MUST_BE_INSIDE_REPOSITORY')
    out.mkdir(parents=True,exist_ok=True)
    checked=verify(ROOT)  # Required to pass BEFORE tests or native optimizer.
    (out/'native_blobs_verified.json').write_text(json.dumps(checked,indent=2,sort_keys=True)+'\n')
    env=os.environ.copy()
    env['PYTHONPATH']=str(ROOT)
    env['OMP_NUM_THREADS']='2'
    execute([sys.executable,'-m','unittest','discover','-s','tests',
             '-p','test_v56_transfer_cost_dev.py','-v'],out/'unit_cost.txt',env)
    execute([sys.executable,'-m','unittest','discover','-s','tests',
             '-p','test_verify_v56_native_source.py','-v'],out/'unit_hash.txt',env)
    result_file=out/'native_learning_curve.json'
    execute([sys.executable,'-m','scripts.benchmark_v56_transfer_cost_dev',
             '--seeds',*map(str,a.seeds),'--output',str(result_file)],
            out/'native_benchmark.txt',env)
    execute([sys.executable, str(ROOT/'scripts/analyze_v56_skill_portfolio_dev.py'),
             '--input', str(result_file),
             '--output', str(out/'equal_skill_portfolio.json')],
            out/'equal_skill_portfolio.log', env)
    evidence=json.loads(result_file.read_text())
    if evidence['seeds']!=list(a.seeds) or len(evidence['records'])!=len(a.seeds):
        raise AssertionError('INCOMPLETE_BENCHMARK_RECORDS')
    for rec in evidence['records']:
        if (not rec['source_preserved_by_freezing'] or not rec['source_qualified']
            or set(rec['outcomes'])!={'pretrained','scratch'}):
            raise AssertionError('TRANSFER_EVIDENCE_OR_RETENTION_MISSING')
    manifest={'status':'COMPLETE_LOCAL_DEV_NOT_SEALED',
              'generated_utc':datetime.now(timezone.utc).isoformat(),
              'python':sys.version,'platform':platform.platform(),
              'requested_seeds':list(a.seeds),
              'native_git_blobs':checked['blobs'],
              'sha256':{p.name:sha256(p) for p in sorted(out.glob('*')) if p.is_file()}}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2,sort_keys=True)+'\n')
    print(json.dumps({'result':'V56_OFFLINE_COMPLETE_DEVELOPMENT_ONLY',
                      'output':str(out),'seeds':a.seeds},sort_keys=True))

if __name__=='__main__':main()
