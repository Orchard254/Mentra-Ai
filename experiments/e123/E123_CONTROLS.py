"""Post-hoc E123 controls; equal cases and frozen checkpoints; no model retraining.

Do NOT treat these after-observation controls as pre-registered independent exams.
"""
import json,sys,torch,time
from pathlib import Path
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
import e123_evidence_stop as E
from e119_relational_transfer import fingerprint
from e122_unknown_stop import StopPolicy as E122Stop, predict as e122_predict

@torch.no_grad()
def masked_predict(case,old,pol,remove='witness'):
    cur=0
    for hop in range(13):
        f,nextnode,_=E.features(case,cur,old)
        if remove=='witness':f[10:16]=0
        elif remove=='graph':f[0:10]=0;f[16]=0
        else:raise ValueError(remove)
        action=int(pol(f[None]).argmax())
        if action==E.ANSWER:return dict(status=action,answer=int(case.values[cur,0]),node=cur)
        if action in (E.INSUFFICIENT,E.CONFLICT):return dict(status=action,answer=None,node=cur)
        if hop==12:return dict(status=-1,answer=None,node=cur)
        cur=nextnode
    raise AssertionError

def run():
    torch.set_num_threads(1)
    results={}
    for seed in (1301,1302,1303):
        src,old,prov=E.load_frozen(seed)
        obj=torch.load(HERE/'results'/f'seed_{seed}.pt',weights_only=True)
        pol=E.EvidencePolicy();pol.load_state_dict(obj['state_dict']);pol.eval().requires_grad_(False)
        assert fingerprint(pol)==obj['fingerprint']
        saved=torch.load(HERE.parent/'mentra_e122'/'results'/f'seed_{seed}_stop.pt',weights_only=True)
        older=E122Stop();older.load_state_dict(saved['state_dict']);older.eval().requires_grad_(False)
        seedout={k:dict(correct=0,total=0) for k in ('E123','no_witness','no_graph','random_untrained','old_E122_no_terminal','feature_rule','exact_symbolic')}
        torch.manual_seed(seed+23001);random_pol=E.EvidencePolicy().eval().requires_grad_(False)
        samples=[]
        # 7 modes x 3 depths x 8 = 168 unique fresh cases / seed.
        for mode_idx,mode in enumerate(E.MODES):
            for depth in (5,7,9):
                for i in range(8):
                    c=E.make_case(src,E.TEST_ALIASES,seed*987451+mode_idx*100003+depth*5309+i*467,depth,48,mode)
                    gold=E.exact_oracle(c)
                    preds={'E123':E.predict(c,old,pol),'no_witness':masked_predict(c,old,pol,'witness'),
                           'no_graph':masked_predict(c,old,pol,'graph'),
                           'random_untrained':E.predict(c,old,random_pol),
                           'old_E122_no_terminal':e122_predict(c.graph,old,older),
                           'feature_rule':E.handcrafted_on_features(c,old),
                           'exact_symbolic':gold}
                    if 'node' not in preds['old_E122_no_terminal']:
                        preds['old_E122_no_terminal']['node']=preds['old_E122_no_terminal']['trace'][-1]['node']
                    for name,p in preds.items():
                        seedout[name]['total']+=1;seedout[name]['correct']+=int(E.correct(p,gold))
                    if len(samples)<8:samples.append(dict(mode=mode,depth=depth,alias=c.graph.alias,
                         expected=E.NAMES[gold['status']],old_E122=E.NAMES[preds['old_E122_no_terminal']['status']] if preds['old_E122_no_terminal']['status']>=0 else 'LIMIT',
                         learned=E.NAMES[preds['E123']['status']] if preds['E123']['status']>=0 else 'LIMIT'))
        stress=dict(correct=0,total=0,heuristic=0,errors=[])
        for mi,mode in enumerate(E.MODES):
            for depth in (7,9,10):
                for i in range(10):
                    c=E.make_case(src,E.TEST_ALIASES,seed*9517+mi*61379+depth*221+i*2387,depth,96,mode)
                    gold=E.exact_oracle(c);p=E.predict(c,old,pol);h=E.handcrafted_on_features(c,old)
                    stress['total']+=1;stress['correct']+=int(E.correct(p,gold));stress['heuristic']+=int(E.correct(h,gold))
                    if not E.correct(p,gold) and len(stress['errors'])<8:
                        stress['errors'].append(dict(mode=mode,depth=depth,expected=E.NAMES[gold['status']],got=E.NAMES[p['status']] if p['status']>=0 else 'LIMIT',expected_node=gold['node'],got_node=p['node']))
        results[str(seed)]=dict(matched=seedout,sample=samples,stress_96_nodes=stress)
        print(seed,{k:str(v['correct'])+'/'+str(v['total']) for k,v in seedout.items()},'STRESS',stress['correct'],'/',stress['total'],flush=True)
    (HERE/'results'/'controls.json').write_text(json.dumps(results,indent=2))
    return results
if __name__=='__main__':run()