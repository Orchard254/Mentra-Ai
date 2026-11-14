"""Further post-training confirmation. Same FIRST simulator family, NEW RNG.
No weights or thresholds are changed. This is not an externally sealed test.
"""
from __future__ import annotations
import json
from e128_intervention import HERE,SEEDS
from e128_controls import evaluate_controls
if __name__=='__main__':
    results=[]
    for seed in SEEDS:
        r=evaluate_controls(seed,n=90,starting=888888)
        results.append(r)
    (HERE/'results'/'confirmation.json').write_text(json.dumps({'runs':results,'note':'same simulator family; no retuning'},indent=2))