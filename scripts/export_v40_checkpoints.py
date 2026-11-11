"""Save V40 dev-only source and chosen sensor models with exact bit verification.

NPZ is a data-only format; no pickle/object deserialization. Every artifact
includes input vectors and exact expected logits for bytewise comparison.
"""
from __future__ import annotations
import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
import torch
from mentra import causal_contrast_v40 as v
from mentra import sensor_causal_bridge_v37 as s


def save_verify(model,observations,path):
    p=Path(path)
    values={f'weight__{k}':t.detach().contiguous().cpu().numpy()
            for k,t in sorted(model.state_dict().items())}
    with torch.no_grad():out=model(observations).detach().contiguous().cpu()
    values['sensor_input']=observations.detach().cpu().numpy()
    values['output_logits']=out.numpy()
    np.savez_compressed(p,**values)
    with np.load(p,allow_pickle=False) as data:
        check=s.Decoder()
        keys={k[len('weight__'):]:torch.from_numpy(data[k].copy())
              for k in data.files if k.startswith('weight__')}
        check.load_state_dict(keys,strict=True)
        with torch.no_grad():actual=check(torch.from_numpy(data['sensor_input'].copy()))
        if not torch.equal(actual,torch.from_numpy(data['output_logits'].copy())):
            raise AssertionError('BINARY_RELOAD_NOT_BIT_EXACT')
        for key,value in model.state_dict().items():
            if not torch.equal(value,check.state_dict()[key]):
                raise AssertionError('BINARY_WEIGHTS_DIFFER')
    return {'file':p.name,'sha256':sha256(p.read_bytes()).hexdigest(),
            'size_bytes':p.stat().st_size,'vectors':len(observations),
            'parameters':sum(p.numel() for p in model.parameters()),
            'logit_bitwise_equal':True,'tensor_bitwise_equal':True}


def main(directory):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2);all_records=[]
    for seed in v.DEV_SEEDS:
        source=v.train_source(seed)
        ids=torch.arange(128,dtype=torch.long)
        bits=s.bit_matrix(ids)
        obs=v.Codec(seed,0).sense(bits,nonce=427)
        result=save_verify(source,obs,directory/f'v40_source_{seed}.npz')
        result.update(seed=seed,domain='source');all_records.append(result)
        for domain in v.DOMAINS:
            d={'related':2,'intermediate':3,'remap':1}[domain]
            codec=v.Codec(seed,d);world=v.worlds_for(seed)[2]
            lab=v.PhysicalLab(world,codec)
            x,y=v.training_data(seed,lab,24)
            choices={mode:v.fit(seed,source,x,y,mode) for mode in ('tune','scratch')}
            probes=v.contrast_experiment(seed,lab,choices['tune'],choices['scratch'])
            choice=min(('tune','scratch'),key=lambda m:probes['scores'][m])
            obs=codec.sense(bits,nonce=427)
            record=save_verify(choices[choice],obs,directory/f'v40_{domain}_{seed}_{choice}.npz')
            record.update(seed=seed,domain=domain,selected=choice,physically_charged_actions=lab.actions)
            all_records.append(record)
        print('seed checkpoints verified',seed,flush=True)
    (directory/'checkpoint_verification.json').write_text(json.dumps(all_records,indent=2,sort_keys=True)+'\n')
    assert len(all_records)==20 and all(r['logit_bitwise_equal'] and r['tensor_bitwise_equal']
                                        for r in all_records)
    print('bit exact',len(all_records),'checkpoints',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--directory',required=True);args=p.parse_args()
    main(args.directory)
