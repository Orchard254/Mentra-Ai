"""Post-hoc development-only comparison of causal challenge allocation.

Uses only old V40 development seeds. This script is diagnostic, not
independent confirmation; sealed seeds are never run.
"""
from __future__ import annotations
import json,random,math
from pathlib import Path
import torch
from mentra import causal_contrast_v40 as v
from mentra import causal_world_v36 as c


def trial(seed,domain,mode):
    worlds=v.worlds_for(seed)
    shift=v.Codec(seed,{'related':2,'intermediate':3,'remap':1}[domain]);lab=v.PhysicalLab(worlds[2],shift)
    source=v.train_source(seed)
    x,y=v.training_data(seed,lab,24)
    tuned=v.fit(seed,source,x,y,'tune');fresh=v.fit(seed,source,x,y,'scratch')
    score={'tune':0.0,'scratch':0.0};probes=[];num_partial=0
    for node in range(3,7):
        contexts=list(c.split_contexts(seed,2,node)[0])
        random.Random(f'V40_ABLATION|{seed}|{node}').shuffle(contexts)
        if mode=='eight_fixed':selected=contexts[:2]
        elif mode=='four_fixed':selected=contexts[:1]
        elif mode=='active_four':
            candidates=[]
            for ctx in contexts[:4]:
                obs=lab.target_free(node,ctx);num_partial+=1
                with torch.no_grad():
                    pt=float(tuned(obs.unsqueeze(0)).sigmoid()[0,node]);ps=float(fresh(obs.unsqueeze(0)).sigmoid()[0,node])
                candidates.append((abs(pt-ps),ctx,obs,pt,ps))
            candidates.sort(reverse=True)
            chosen=candidates[0]
            selected=[chosen]
        else:raise ValueError('BAD_POLICY')
        for item in selected:
            if isinstance(item,tuple):
                _,ctx,obs,pt,ps=item
            else:
                ctx=item;obs=lab.target_free(node,ctx);num_partial+=1
                with torch.no_grad():
                    pt=float(tuned(obs.unsqueeze(0)).sigmoid()[0,node]);ps=float(fresh(obs.unsqueeze(0)).sigmoid()[0,node])
            o0=lab.reference(node,ctx,0);o1=lab.reference(node,ctx,1)
            d0=float(torch.linalg.vector_norm(obs-o0));d1=float(torch.linalg.vector_norm(obs-o1))
            guess=int(d1<d0)
            for name,p in (('tune',pt),('scratch',ps)):
                p=max(min(p,1-1e-8),1e-8)
                score[name]-=guess*math.log(p)+(1-guess)*math.log(1-p)
            probes.append({'node':node,'context':ctx,'guess':guess,'truth_for_posthoc':worlds[2].query(node,ctx),
                           'pt':pt,'ps':ps,'d0':d0,'d1':d1})
    choice=min(('tune','scratch'),key=lambda mode:score[mode])
    return {'seed':seed,'domain':domain,'policy':mode,'score':score,'choice':choice,
            'pseudo_correct':sum(z['guess']==z['truth_for_posthoc'] for z in probes),
            'pseudo_total':len(probes),'diagnostic_actions':lab.actions-24,
            'diagnostic_partial':num_partial,'diagnostic_forced':2*len(probes),
            'total_actions':lab.actions,'all_contexts_training':all(z['context'] in c.split_contexts(seed,2,z['node'])[0] for z in probes),
            'probes':probes}

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args()
    out=[]
    for seed in v.DEV_SEEDS:
        for domain in v.DOMAINS:
            for policy in ('four_fixed','eight_fixed','active_four'):
                out.append(trial(seed,domain,policy))
        print('seed done',seed,flush=True)
    Path(a.out).write_text(json.dumps(out,indent=2,sort_keys=True)+'\n')
    print({d:{arm:[r['choice'] for r in out if r['domain']==d and r['policy']==arm] for arm in ('four_fixed','eight_fixed','active_four')} for d in v.DOMAINS},flush=True)
