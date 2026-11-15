"""Installed CLI smoke: generated data, frozen tokenizer, stages, baselines and seeds on CPU."""
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]


def test_end_to_end_staged_cli(tmp_path):
    env={**os.environ,'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1'}
    def command(*args):
        result=subprocess.run([sys.executable,*map(str,args)],cwd=tmp_path,env=env,capture_output=True,text=True,timeout=120,check=False)
        assert result.returncode==0,result.stdout+result.stderr
        return result.stdout
    command(ROOT/'scripts/make_demo_data.py','--root',tmp_path,'--steps',2)
    config=tmp_path/'curriculum.demo.json'
    assert 'leakage' in command('-m','mentra','v2','check-data','--curriculum',config)
    command('-m','mentra','v2','fit-tokenizer','--curriculum',config,'--out','runs/demo')
    command('-m','mentra','v2','run-curriculum','--curriculum',config,'--out','runs/demo','--device','cpu')
    command('-m','mentra','v2','run-curriculum','--curriculum',config,'--out','runs/shuffled','--device','cpu','--mode','shuffled')
    command('-m','mentra','v2','run-curriculum','--curriculum',config,'--out','runs/seeds','--device','cpu','--seeds',42,43)
    output=command('-m','mentra','v2','compare','runs/demo','runs/shuffled','runs/seeds')
    assert 'labels | 384 | 384 | 384 | 384' in output
    assert 'seed=43' in output and 'prompt |' in output
    report=(tmp_path/'runs/demo/report.md').read_text()
    assert '## Retention' in report and '| sentences |' in report
    a=json.loads((tmp_path/'runs/demo/summary.json').read_text())
    b=json.loads((tmp_path/'runs/shuffled/summary.json').read_text())
    assert a['identity']['tokenizer_sha256']==b['identity']['tokenizer_sha256']
    assert a['initial_weights_sha256']==b['initial_weights_sha256']
