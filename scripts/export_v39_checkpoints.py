"""Reproduce/check V39 sensor weights as NON-pickle NPZ; no sealed seeds."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from mentra import holdout_policy_v39 as v
from mentra import sensor_causal_bridge_v37 as v37


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_checkpoint(path,model,codec):
    with torch.no_grad():
        inp=codec.sense(v37.bit_matrix(torch.arange(128,dtype=torch.long)),nonce=72460)
        out=model(inp)
    data={f'param__{key}':param.detach().cpu().contiguous().numpy()
          for key,param in model.net.state_dict().items()}
    data['sensor_inputs']=inp.cpu().numpy()
    data['decoder_outputs']=out.detach().cpu().numpy()
    np.savez_compressed(path,**data)
    return {'sha256':digest(path),'bytes':path.stat().st_size,
            'tensors':len(model.net.state_dict()),'probe_vectors':128,
            'parameter_count':sum(p.numel() for p in model.parameters())}


def verify_checkpoint(path):
    with np.load(path,allow_pickle=False) as data:
        state={key.removeprefix('param__'):torch.from_numpy(np.array(data[key],copy=True))
               for key in data.files if key.startswith('param__')}
        inp=torch.from_numpy(np.array(data['sensor_inputs'],copy=True))
        expected=torch.from_numpy(np.array(data['decoder_outputs'],copy=True))
    model=v37.Decoder()
    model.net.load_state_dict(state,strict=True)
    model.eval()
    with torch.no_grad():actual=model(inp)
    return bool(torch.equal(actual,expected))


def build(out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2)
    records=[]
    for seed in v.DEV_SEEDS:
        source,source_meta=v.train_source(seed)
        fname=f'seed_{seed}_source.npz'
        saved=save_checkpoint(out/fname,source,v.Codec(seed,0))
        records.append({'seed':seed,'kind':'source','file':fname,'model':saved,
                        'source_training_steps':source_meta['source_steps']})
        for domain,domain_id in (('related',2),('intermediate',3),('remap',1)):
            codec=v.Codec(seed,domain_id)
            x,y,_=v.action_dataset(seed,v.worlds_for(seed)[2],codec)
            with torch.no_grad():_,*_,dist=v.v38.shift_alarm(source,x,y)
            candidate,meta=v.adapt_policy(seed,source,x,y,'race_12_28',dist)
            fname=f'seed_{seed}_{domain}_selected.npz'
            saved=save_checkpoint(out/fname,candidate,codec)
            records.append({'seed':seed,'kind':domain,'file':fname,'model':saved,
                            'selected_mode':meta['choice'],'current_update_steps':meta['total_update_steps'],
                            'source_training_steps':source_meta['source_steps']})
    checks={'version':'V39','storage':'numpy npz, no pickle','development_only':True,
            'records':records,'all_bit_exact':all(verify_checkpoint(out/r['file']) for r in records)}
    (out/'checkpoint_manifest.json').write_text(json.dumps(checks,indent=2,sort_keys=True)+'\n')
    return checks


def verify(out):
    out=Path(out)
    records=json.loads((out/'checkpoint_manifest.json').read_text())['records']
    detail=[]
    for record in records:
        fname=out/record['file']
        detail.append({'file':record['file'],'sha256_match':digest(fname)==record['model']['sha256'],
                       'bit_exact':verify_checkpoint(fname)})
    return detail

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dir',required=True);p.add_argument('--verify',action='store_true')
    args=p.parse_args()
    result=verify(args.dir) if args.verify else build(args.dir)
    if args.verify:
        if not all(row['sha256_match'] and row['bit_exact'] for row in result):raise SystemExit('BINARY_VERIFICATION_FAILED')
        print('bit-exact binary checkpoints',len(result),'PASS')
    else:print('saved',len(result['records']),'checkpoints; bit-exact',result['all_bit_exact'])
