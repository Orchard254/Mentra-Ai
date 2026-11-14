"""E112 matched random-frozen-character control: same new architecture/budget.

This initializes ONLY a control embedding; never overwrites any Mentra state.
"""
import argparse, copy, json, random, types, time
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
import e112_missing_letters as e


def run(seed=1301,data_seed=112031,steps=700):
    torch.set_num_threads(1);start=time.perf_counter()
    data,_=e.make_data(data_seed)
    reserved=e.reserved_patterns(data,data_seed)
    forbidden={pattern for item in reserved.values() for pattern in item.values()}
    rng=random.Random(seed+230);x=[];y=[]
    for w in data['new_train']+data['familiar']:
        count=26 if w in e.HARD else (12 if w in data['familiar'] else 3)
        for _ in range(count):
            for _ in range(25):
                n=rng.randint(1,3)
                m=e.mask_word(w,n,rng,contiguous=(rng.random()<.65))
                if m not in forbidden:break
            else:continue
            x.append(m);y.append(w)
    xt=e.tokenize_masked(x);yt=e.tokenize_targets(y)
    torch.manual_seed(seed+97000)
    chars=nn.Embedding(27,16,padding_idx=0).eval().requires_grad_(False)
    proxy=types.SimpleNamespace(encoder=types.SimpleNamespace(chars=chars))
    torch.manual_seed(seed+112000)
    model=e.MissingLetterHead();opt=torch.optim.AdamW(model.parameters(),lr=.005,weight_decay=.0001)
    best=-1;best_state=None;best_step=None
    for step in range(1,steps+1):
        idx=torch.randint(len(x),(128,))
        xx=xt[idx];yy=yt[idx];logits=model(xx,chars)
        at=xx==e.MASK
        loss=F.cross_entropy(logits[at],yy[at]-1)
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        if step%35==0 or step==steps:
            score=e.exam(model,proxy,data['new_dev'],data_seed,1)['correct']
            if score>best:
                best=score;best_step=step;best_state=copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state);model.eval().requires_grad_(False)
    result={k:e.exam(model,proxy,data[k],data_seed,2 if k=='new_test' else 3) for k in ('new_test','new_nonce')}
    return {'seed':seed,'control':'frozen random embedding, same missing-letter head and optimizer steps',
            'selected_dev_step':best_step,'selection_dev_correct':best,'new_test':result['new_test'],
            'new_nonce':result['new_nonce'],'trainable_parameters':e.model_cost(model),
            'random_embedding_not_updated':not any(x.requires_grad for x in chars.parameters()),
            'time_seconds':round(time.perf_counter()-start,2)}

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--seed',type=int,default=1301);a.add_argument('--steps',type=int,default=700)
    args=a.parse_args();r=run(args.seed,steps=args.steps)
    dst=e.HERE/'results'/f'seed_{args.seed}'/'random_embedding_control.json';dst.write_text(json.dumps(r,indent=2))
    print(json.dumps({'seed':r['seed'],'new_test':r['new_test']['correct'],'new_nonce':r['new_nonce']['correct'],'dev':r['selection_dev_correct'],'seconds':r['time_seconds']},indent=2))