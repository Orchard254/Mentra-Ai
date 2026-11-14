"""Fit new E116 gates on cached REAL greedy errors, with word-family holdout.
No artificial E109 output substitutions are used. All old models frozen.
"""
from e116_genuine_error_detector import *
from e114_help_router import generated_decodes
from e115_direct_feedback import DirectFeedback,direct_scores


def read_data():
    words,exclude=get_dictionary()
    splits=np.asarray([split_word(w) for w in words]);parts={k:[] for k in ('train','dev','test')}
    details={}
    for seed in SEEDS:
        d=np.load(ROOT_OUT/f'data_{seed}.npz')
        X=d['X'];Y=d['y']
        assert len(X)==len(words)==len(Y) and X.shape[1]==DIM
        errs=json.loads((ROOT_OUT/f'natural_errors_{seed}.json').read_text())
        assert sum(Y)==len(errs)
        for split in parts:
            idx=np.flatnonzero(splits==split)
            parts[split]+= [{'feat':feat,'error':int(y),'seed':seed,'word':words[int(i)]} for i,feat,y in zip(idx,X[idx],Y[idx])]
        details[str(seed)]={'true_errors':len(errs),'data_sha256':hashlib.sha256((ROOT_OUT/f'data_{seed}.npz').read_bytes()).hexdigest()}
    return parts,details,exclude


def run(steps=250):
    torch.set_num_threads(1)
    out=ROOT_OUT/'results';out.mkdir(exist_ok=True)
    parts,source_data,excluded=read_data()
    for k,v in parts.items():print('DATA',k,len(v),'errors',sum(x['error'] for x in v),flush=True)
    train=parts['train'];dev=parts['dev'];test=parts['test']
    selections={};models={};tests={}
    for seed in SEEDS:
        m,meta=train_network(train,seed,steps=steps)
        score=neural_probs(m,dev)
        t,dev_result=tune_threshold(score,dev,max_fpr=.001)
        models[seed]=m;selections[str(seed)]={'threshold':t,'dev':dev_result,'train':meta,'sha':fingerprint(m)}
        print('TRAIN',seed,meta,'DEV',dev_result,'threshold',t,flush=True)
    base_thresh,base_dev=tune_threshold(min_conf_score(dev),dev,.001)
    base_test=metrics_at(min_conf_score(test),test,base_thresh)
    print('BASELINE',base_dev,'TEST',base_test,flush=True)
    for seed,m in models.items():
        p=neural_probs(m,test)
        metric=metrics_at(p,test,selections[str(seed)]['threshold'])
        test_errors=[{'source_seed':r['seed'],'word':r['word'],'score':round(float(score),6),'flag':bool(score>=selections[str(seed)]['threshold'])} for r,score in zip(test,p) if r['error']]
        (out/f'heldout_genuine_errors_{seed}.json').write_text(json.dumps(test_errors,indent=2))
        torch.save({'scope':'E116 genuine errors E106 surrogate; not Academy','state':m.state_dict(),
                    'seed':seed,'fingerprint':fingerprint(m),'threshold':selections[str(seed)]['threshold']},out/f'learned_error_gate_{seed}.pt')
        tests[str(seed)]={'error_detection':metric,'min_conf_baseline':base_test,'head_sha':fingerprint(m)}
        print('TEST',seed,metric,flush=True)
    # Historical targets, never seen by gate training, dev, or test.
    historical=[];parent_hashes={}
    for seed in SEEDS:
        parents,_,_,known=load_parents(seed)
        source,recognizer,pos,rev,router,cloze=parents
        src2,memory,bank=load_memory(seed)
        mods=dict(zip(('source','recognizer','pos','reverse','router','cloze'),parents))|{'memory':memory}
        old_sig=signature(mods)
        snapshot=old_snapshot(parents,known)
        assert fingerprint(source)==fingerprint(src2)
        words=['exasperation','expensively']
        rows=generated_decodes(words,source,rev,seed,aug_known=0,aug_oov=0,bank=set(bank))
        add_memory_proposals(rows,source,memory,bank)
        # convert to input features without target
        for r in rows:
            r['feat']=feature_from_prob(torch.tensor(r['token_probs']),r['observed'])
            r['error']=int(r['observed']!=r['gold'])
            x={'source_seed':seed,'word':r['gold'],'observed':r['observed'],'error':r['observed']!=r['gold'],
               'proposed':r['candidate'],'e113_fixed_gate':baseline_outputs([r])['e113_fixed_gate'][0]}
            for gate_seed,m in models.items():
                confidence=float(neural_probs(m,[r])[0]);accept=confidence>=selections[str(gate_seed)]['threshold'] and r['candidate'] is not None
                x[f'e116_{gate_seed}']={'error_risk':round(confidence,6),'flagged':bool(confidence>=selections[str(gate_seed)]['threshold']),
                     'output':r['candidate'] if accept else r['observed']}
            historical.append(x)
        assert old_sig==signature(mods)
        assert_equal_snapshots(snapshot,old_snapshot(parents,known))
        assert all(not p.requires_grad for v in mods.values() for p in v.parameters())
        parent_hashes[str(seed)]=old_sig
        print('HIST',seed,[x for x in historical if x['source_seed']==seed],flush=True)
        del parents,source,recognizer,pos,rev,router,cloze,src2,memory
    # Additional truly native E109 greedies on arbitrary nonce word forms (no induced flips).
    nonce_rng=random.Random(116311);nonce=[];seen=set(excluded)
    while len(nonce)<1200:
        w=''.join(nonce_rng.choices('abcdefghijklmnopqrstuvwxyz',k=nonce_rng.randint(4,12)))
        if w not in seen:nonce.append(w);seen.add(w)
    nonce_test={}
    for parentseed in SEEDS:
        pa,_,_,_=load_parents(parentseed)
        rows=collect(parentseed,nonce,pa[0],pa[3]);nonce_test[str(parentseed)]={}
        for g,m in models.items():
            nonce_test[str(parentseed)][str(g)]=metrics_at(neural_probs(m,rows),rows,selections[str(g)]['threshold'])
        nonce_test[str(parentseed)]['min_confidence']=metrics_at(min_conf_score(rows),rows,base_thresh)
        print('NONCE',parentseed,'errors',sum(x['error'] for x in rows), 'gate 1301',nonce_test[str(parentseed)]['1301'],flush=True)
    payload={'name':'E116_TRUE_GREEDY_FAILURE_LEARNING','scope':'E106/E108/E109/E110/E111/E112 research surrogate, not official Mentra Academy',
       'protocol':'SHA256 first four character word-family groups, 60/20/20 train/dev/test. Last test untouched by tuning.',
       'strict_freeze':True,'parent_fingerprints':parent_hashes,
       'caveats':['No gold lexical targets passed to detector at inference; E109 outputs and probabilities only.',
          'Real greedy E109 mistakes only; zero induced mistakes in training or tests.',
          'Training test split chosen after initial full dictionary error scan, so not an independently protected exam.',
          'New E116 detector learns whether a response is wrong, not a general method to recover arbitrary correct answers.',
          'E112 memory bank only 114 known words, so correction opportunities are rare beyond two historical errors.',
          'Always compare to direct deterministic reversal (perfect); all old ancestor drafts remain unmerged.'],
       'input_dictionary_count':112796,'evaluated_unique_words':sum(len(v) for v in parts.values())//3,
       'excluded_prior_word_types':len(excluded),'cache_sha256':source_data,
       'split_counts':{k:{'n':len(v),'natural_failures':sum(r['error'] for r in v)} for k,v in parts.items()},
       'trainable_params_per_gate':sum(p.numel() for p in models[1301].parameters()),
       'dev_selection':selections,'baseline_min_confidence':{'threshold':base_thresh,'dev':base_dev,'test':base_test},
       'test':tests,'historical_probes':historical,'fresh_nonce':nonce_test,'parent_checks_passed':True,
       'raw_original_scan':{'1301':129,'1302':79,'1303':189},'test_errors_viewed_only_after_train':True}
    (out/'summary.json').write_text(json.dumps(payload,indent=2))
    return payload

if __name__=='__main__':
  a=argparse.ArgumentParser();a.add_argument('--steps',type=int,default=250);args=a.parse_args();run(args.steps)