"""E124 counterfactual source-correlation and real frozen E121 graph reuse audit."""
from __future__ import annotations
import copy,hashlib,json,math
from pathlib import Path
import numpy as np
import torch
import e124_trust as T
import e123_evidence_stop as E
from e119_relational_transfer import fingerprint
HERE=Path(__file__).resolve().parent

def load_parents(seed):
    source, old, prov=E.load_frozen(seed)
    prior=torch.load(HERE.parent/'mentra_e123'/'results'/f'seed_{seed}.pt',weights_only=True)
    policy=E.EvidencePolicy();policy.load_state_dict(prior['state_dict']);policy.eval().requires_grad_(False)
    assert fingerprint(policy)==prior['fingerprint']
    h=dict(memory=fingerprint(source['memory']),type=fingerprint(source['type']),e121=fingerprint(old),e123=fingerprint(policy))
    return source,old,policy,prov,h

def _split_duplicate_source(b):
    """Counterfactual before discovering a shared origin: take one provenance
    group with a repeated report and *falsely* assign its two halves separate
    independent source IDs with identical observed histories and same votes.
    Corrected view merges them back into one origin. No answer changed.
    """
    x=b.features.copy();mask=b.mask.copy()
    for i in range(len(x)):
        # group 0 is 5-9 copied reports and originally genuinely ONE source.
        orig=b.examples[i]['origins'][0]
        if len(orig['claims'])<4:continue
        n=len(orig['claims']);half=n//2;fragments=(orig['claims'][:half],orig['claims'][half:])
        for slot,claims in [(0,fragments[0]),(3,fragments[1])]:
            k=len(claims);frac=sum(claims)/k
            x[i,slot,0]=2*int(frac>=.5)-1
            x[i,slot,3]=np.log1p(k)/np.log(11)
            x[i,slot,4]=frac
            x[i,slot,5]=max(frac,1-frac)
            if slot==3:
                x[i,slot,1:3]=x[i,0,1:3]
                mask[i,slot]=1
    return T.Batch(x,mask,b.target,b.examples)

def counterfactuals(net,seed,n=1000):
    batch=T.make_batch(seed,n,'positive_copy')
    probs=T.scores(net,batch)
    bad=_split_duplicate_source(batch)
    wrong_metadata=T.scores(net,bad)
    # Confidence in majority of copied origin before versus after provenance correction.
    origin0_vote=np.array([v['origins'][0]['vote'] for v in batch.examples])
    support_known=np.where(origin0_vote==1,probs,1-probs)
    support_false=np.where(origin0_vote==1,wrong_metadata,1-wrong_metadata)
    # On cases copied source is actually wrong, compare false confidence.
    wrong=origin0_vote!=batch.target
    return dict(n=n,bad_source_wrong=int(wrong.sum()),
      mean_conf_in_copied_source_correct_metadata=round(float(support_known.mean()),5),
      mean_conf_in_copied_source_false_independence=round(float(support_false.mean()),5),
      mean_false_conf_in_wrong_copied_source_correct_metadata=round(float(support_known[wrong].mean()),5),
      mean_false_conf_in_wrong_copied_source_false_independence=round(float(support_false[wrong].mean()),5),
      fraction_correcting_false_independence_in_expected_direction=round(float(np.mean(support_false>support_known)),5),
      avg_absolute_change=round(float(np.abs(probs-wrong_metadata).mean()),5),
      snapshot=[dict(truth=int(batch.target[i]),copied_vote=int(origin0_vote[i]),
        p1_correct_metadata=round(float(probs[i]),5),p1_mislabeled_independent=round(float(wrong_metadata[i]),5)) for i in range(8)])

def route_frozen_graph(case,old,max_hops=12):
    """E121 learned scorer selects rows. A FIXED matching rule supplies the
    traversal and END condition, since E124 only trains trust aggregation.
    This is an explicit engineered scaffold, not an autonomous stopping gate.
    """
    cur=0;trace=[]
    for h in range(max_hops+1):
        f,nextnode,_=E.features(case,cur,old)
        valid1=(float(f[3])>.87 and float(f[5])>.5)
        valid2=(float(f[4])>.87 and float(f[6])>.5)
        if not valid1:return cur,h,'endpoint',trace
        if valid2:return cur,h,'ambiguous',trace
        if h==max_hops:return cur,h,'limit',trace
        trace.append((cur,nextnode));cur=nextnode
    return cur,h,'limit',trace

def graph_replay(net,ck,seed,source,old,per_mode=160):
    """No gold path or source reliability available to inference. Graph end
    is determined by fixed E121-scored route; trust model classifies claim.
    The data generator still uses path oracle to *place* evidence during setup.
    """
    total=0;aligned=0;outcomes=[];cases=[]
    for modeid,(nodes,depths) in enumerate([(24,[4,5,6]),(48,[7,8,9])]):
        trust=T.make_batch(seed*10187+120310+modeid,per_mode)
        for i in range(per_mode):
            depth=depths[i%3]
            case=E.make_case(source,E.TEST_ALIASES,seed*217+707707+modeid*10000+i*431,depth,nodes,'missing')
            oracle=E.exact_oracle(case)
            current,hops,stop,trace=route_frozen_graph(case,old)
            aligned+=(current==oracle['node'] and stop=='endpoint')
            p=float(T.scores(net,T.Batch(trust.features[i:i+1],trust.mask[i:i+1],trust.target[i:i+1],trust.examples[i:i+1]))[0])
            answerable= p>=ck['threshold'] or p<=1-ck['threshold']
            prediction=int(p>=.5) if answerable else None
            outcomes.append(dict(mode=modeid,depth=depth,gold=int(trust.target[i]),p=round(p,4),decision=prediction,
                correct=(prediction==trust.target[i]) if prediction is not None else None, aligned=current==oracle['node'] and stop=='endpoint'))
            if len(cases)<10:cases.append(dict(mode='long_graph' if modeid else 'short_graph',query_alias=case.graph.alias,
                actual_hops=depth,selected_hops=hops,status=stop,expected_node=oracle['node'],selected_node=current,
                response='ABSTAIN' if prediction is None else str(prediction),gold=int(trust.target[i]),
                estimated_p1=round(p,4)))
            total+=1
    answered=sum(v['decision'] is not None for v in outcomes)
    correct=sum(v['correct'] == True for v in outcomes)
    bad=sum(v['correct'] == False for v in outcomes)
    return dict(n=total,aligned=aligned,answered=answered,correct=correct,wrong=bad,abstained=total-answered,
                caveat='Fixed matching and endpoint rule; learned E121 row score + E124 trust; not autonomously learned stopping',examples=cases)

def run():
    torch.set_num_threads(1)
    rep=dict(experiment='E124_COUNTERFACTUALS_AND_FROZEN_GRAPH_REUSE',runs=[])
    for seed in T.SEEDS:
        net,ck=T.load(seed)
        source,old,policy,prov,before=load_parents(seed)
        parentpt=[HERE.parent/'mentra_e119'/'results'/f'seed_{seed}'/'relationship_memory.pt',
                  HERE.parent/'mentra_e119'/'results'/f'seed_{seed}'/'type_links.pt',
                  HERE.parent/'mentra_e121'/'results'/f'seed_{seed}.pt',
                  HERE.parent/'mentra_e123'/'results'/f'seed_{seed}.pt']
        filehash=[hashlib.sha256(p.read_bytes()).hexdigest() for p in parentpt]
        cf=counterfactuals(net,seed*379+193,1000)
        replay=graph_replay(net,ck,seed,source,old)
        after=dict(memory=fingerprint(source['memory']),type=fingerprint(source['type']),e121=fingerprint(old),e123=fingerprint(policy))
        assert before==after and filehash==[hashlib.sha256(p.read_bytes()).hexdigest() for p in parentpt]
        rep['runs'].append(dict(seed=seed,parent_fingerprints=before,counterfactual=cf,graph_replay=replay))
        print('seed',seed,'graph',replay['aligned'],replay['correct'],replay['wrong'],replay['abstained'],
              'counterfactual wrong-origin conf',cf['mean_false_conf_in_wrong_copied_source_correct_metadata'],
              cf['mean_false_conf_in_wrong_copied_source_false_independence'],flush=True)
    (HERE/'results'/'controls.json').write_text(json.dumps(rep,indent=2,default=lambda x:x.item() if isinstance(x,np.generic) else str(x)))
    return rep
if __name__=='__main__':run()