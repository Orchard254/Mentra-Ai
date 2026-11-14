"""E117 ablation: remove all genuine E109 train errors, replace with equal count
of other correct TRAIN-only words. Do not touch dev/test, do not overwrite the
experimental primary candidate heads. Same architecture and optimizer steps.
"""
from e117_open_vocabulary_repair import *

def run(steps=325):
    words,split,states=build_split()
    hard_ids=set.union(*(states[str(s)]['errors'] for s in SEEDS)) & set(split['train'])
    all_hard={words[i] for i in hard_ids}
    results={'design':'E117 identical-size learning without any E109 naturally wrong training word',
             'heldout_native_errors_by_source':{},'hard_word_types_removed':len(all_hard),'ablations':{}}
    rng=random.Random(117844)
    for seed in SEEDS:
        tr,dv,meta=make_training_words(words,split,states,seed)
        train_base=set(tr)-all_hard
        candidate=[words[i] for i in split['train'] if words[i] not in set(tr) and not any(states[str(s)]['labels'][i] for s in SEEDS)]
        rng.shuffle(candidate)
        replacement=candidate[:len(all_hard)]
        assert len(replacement)==len(all_hard)
        controltrain=sorted(train_base|set(replacement))
        assert len(controltrain)==len(tr) and not set(controltrain)&set(dv)
        model,selection,hashes=train_one(seed,controltrain,dv,steps=steps,save_name=f'ablation_{seed}.pt')
        parents,_,_,_=load_parents(seed);src=parents[0]
        real_native=[words[i] for i in split['test'] if states[str(seed)]['labels'][i]]
        preds=inspect_candidates(model,src,real_native)
        correct=sum(p==w for p,w in zip(preds,real_native))
        results['ablations'][str(seed)]={'train_word_count':len(controltrain),'dev':selection,'native_error_correct':correct,
                          'native_error_total':len(real_native),'sha':fingerprint(model),
                          'native_failures':[{'input':w[::-1],'target':w,'candidate':p} for w,p in zip(real_native,preds) if p!=w]}
        print('NO-HARD-ERROR CONTROL',seed,correct,'/',len(real_native),'dev',selection,flush=True)
    (OUT/'ablation_results.json').write_text(json.dumps(results,indent=2));return results
if __name__=='__main__':run()