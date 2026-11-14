"""End-to-end, no-oracle cross-skill repair on heldout real native E109 output.
The learned E116 gate requests E112 on flagged outputs only, then accepts
proposals satisfying E112's already frozen unique-consistent candidate test.
"""
from e116_run_cached import *
from e113_cross_skill_repair import proposals_from_memory
from e109_reverse_recovery import predict_words

def run():
    torch.set_num_threads(1)
    chunks,*_=read_data();test=chunks['test']
    report={}
    for gate_seed in SEEDS:
        snap=torch.load(ROOT_OUT/'results'/f'learned_error_gate_{gate_seed}.pt',weights_only=True,map_location='cpu')
        model=NaturalErrorGate();model.load_state_dict(snap['state']);model.eval().requires_grad_(False)
        assert fingerprint(model)==snap['fingerprint']
        score=neural_probs(model,test)
        indices=[i for i,p in enumerate(score) if p>=snap['threshold']]
        decisions={}
        for parent_seed in SEEDS:
            sub=[ix for ix in indices if test[ix]['seed']==parent_seed]
            if not sub:continue
            ancestor,_,_,known=load_parents(parent_seed)
            src,rev=ancestor[0],ancestor[3]
            _,memory,bank=load_memory(parent_seed)
            words=[test[ix]['word'] for ix in sub]
            predicted=predict_words(rev,src,[w[::-1] for w in words])
            proposals,actions=proposals_from_memory(predicted,src,memory,bank)
            for ix,raw,proposal,act in zip(sub,predicted,proposals,actions):
                decisions[ix]={'gold':test[ix]['word'],'observed':raw,
                               'proposal':proposal if act is not None else None,'accepted':act is not None,
                               'new':proposal if act is not None else raw,'source_seed':parent_seed}
        repaired=sum(int(d['observed']!=d['gold'] and d['new']==d['gold']) for d in decisions.values())
        broken=sum(int(d['observed']==d['gold'] and d['new']!=d['gold']) for d in decisions.values())
        changed=sum(int(d['observed']!=d['new']) for d in decisions.values())
        proposed=sum(int(d['proposal'] is not None) for d in decisions.values())
        result={'heldout_total':len(test),'original_errors':sum(r['error'] for r in test),
                'requested_help':len(indices),'e112_unique_proposals':proposed,
                'accepted_changes':changed,'repaired':repaired,'broken':broken,
                'after_correct':len(test)-sum(r['error'] for r in test)+repaired-broken,
                'changed_cases':list(d for d in decisions.values() if d['new']!=d['observed'])}
        report[str(gate_seed)]=result
        print(gate_seed,{k:v for k,v in result.items() if k!='changed_cases'},flush=True)
    (ROOT_OUT/'results'/'end_to_end.json').write_text(json.dumps(report,indent=2))
    return report
if __name__=='__main__':run()