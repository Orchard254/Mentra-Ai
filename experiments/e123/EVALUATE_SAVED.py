"""Read-only rerun of E123's predeclared heldout sets from exact saved weights."""
import json,time,sys,torch
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import e123_evidence_stop as E
from e119_relational_transfer import fingerprint
HERE=Path(__file__).resolve().parent

def run():
    torch.set_num_threads(1)
    records=[]
    sets=[('new_alias_short',E.HOLDOUT_IN_FAMILY,(1,2,3),12,24,False),
          ('new_parent_long',E.TEST_ALIASES,(4,5,6),24,24,False),
          ('large_graph_long',E.TEST_ALIASES,(7,9,10),48,18,False),
          ('near_threshold',E.TEST_ALIASES,(4,6,8),48,18,True)]
    for seed in (1301,1302,1303):
        print('E123 restored seed',seed,flush=True)
        source,old,prov=E.load_frozen(seed)
        path=HERE/'results'/f'seed_{seed}.pt';obj=torch.load(path,weights_only=True)
        net=E.EvidencePolicy();net.load_state_dict(obj['state_dict']);net.eval().requires_grad_(False)
        assert fingerprint(net)==obj['fingerprint']
        source_old={k:fingerprint(source[k]) for k in ('memory','type')}
        old_fp=fingerprint(old)
        rec=dict(seed=seed,new_fingerprint=obj['fingerprint'],params=E.param_count(net),frozen_parent=prov,test={},failures={})
        for name,aliases,depths,n,k,border in sets:
            vals,err=E.eval_group(source,old,net,aliases,seed*30013+len(name),depths,n,k,border)
            rec['test'][name]=vals;rec['failures'][name]=err
            totals={metric:sum(v[metric] for v in vals.values()) for metric in ('correct','total','heuristic','oracle','naive')}
            print(' ',name,totals,flush=True)
        rec['counterfactual'],rec['counterfactual_examples']=E.counterfactual_tests(source,old,net,seed,80)
        assert source_old=={k:fingerprint(source[k]) for k in ('memory','type')}
        assert old_fp==fingerprint(old)
        rec['frozen_verified']=True
        (HERE/'results'/f'seed_{seed}.json').write_text(json.dumps(rec,indent=2))
        records.append(rec)
        print('  CF',rec['counterfactual'],flush=True)
    report={'experiment':'E123 evidence-guided stop without terminal flag',
            'note':'strict evaluation compares stopping NODE as well as class and answer',
            'frozen_parent':True,'teacher_threshold':E.THRESHOLD,
            'train_word_root_split':'E121/E122 composer train/dev/heldout roots',
            'training_modes':E.MODES,'feature_names':E.FEATURE_NAMES,
            'seeds':records}
    (HERE/'results'/'summary.json').write_text(json.dumps(report,indent=2))
    return report
if __name__=='__main__':run()