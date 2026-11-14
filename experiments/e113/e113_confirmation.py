"""E113 confirmation: prospective *post-threshold* fresh word test only.

0 new optimizer updates; all previous E106-E112 weights checked immutable.
The 0.75 confidence threshold was selected after examining historical/dev
false repairs. This is fresh word-type confirmation but NOT independent sealed
adjudication of the research idea.
"""
from __future__ import annotations
import json,sys,hashlib,random
from pathlib import Path
import torch
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from e113_cross_skill_repair import make_fresh_words, CONFIDENCE, REVERSE_UNCERTAINTY_GATE,SEEDS,lexicon_baseline
from e112_memory import load_memory,predict as neural_predict
from e112_missing_letters import load_parents, fingerprint, old_snapshot,assert_equal_snapshots
from e109_reverse_recovery import tokenize_words,predict_words


def repair_reversed_inputs(given,source,reverse,memory,bank,ablation_bank=None):
    """Compute likely error positions using frozen E109 BEFORE asking E112.

    Does not use target labels to decide whether/how to correct an input.
    """
    raw=predict_words(reverse,source,given)
    bankset=set(bank)
    suspects=[];owners=[];info={}
    for start in range(0,len(given),256):
        x=tokenize_words(given[start:start+256])
        with torch.no_grad():prob,_,_=reverse(x,source.encoder.chars)
        for j,observed in enumerate(raw[start:start+256]):
            i=start+j
            if observed in bankset:continue
            for pos,char in enumerate(observed):
                old_p=float(prob[j,pos,ord(char)-96])
                if old_p>=REVERSE_UNCERTAINTY_GATE:continue
                suspects.append(observed[:pos]+'_'+observed[pos+1:])
                owners.append((i,pos))
                info[(i,pos)]=old_p
    votes={}
    for start in range(0,len(suspects),256):
        patterns=suspects[start:start+256]
        if not patterns:continue
        pred,conf=neural_predict(memory,source,patterns,bank)
        for j,(candidate,c) in enumerate(zip(pred,conf)):
            owner,pos=owners[start+j]
            prior=raw[owner]
            if ablation_bank is not None:
                candidate=ablation_bank[bank.index(candidate)]
            if c<CONFIDENCE or candidate==prior or len(candidate)!=len(prior):continue
            if all(k==pos or a==b for k,(a,b) in enumerate(zip(prior,candidate))):
                votes.setdefault(owner,[]).append((candidate,c,pos,info[(owner,pos)]))
    fixed=list(raw)
    changes=[]
    for idx,items in votes.items():
        if len({item[0] for item in items})!=1:continue
        word,mem_p,pos,old_p=max(items,key=lambda item:item[1]);fixed[idx]=word
        changes.append({'index':idx,'reversed_input':given[idx], 'old_output':raw[idx],
                        'candidate':word,'memory_confidence':mem_p,'reversal_confidence':old_p,
                        'candidate_matches_visible_characters':True})
    return raw,fixed,changes,len(suspects)


def corrected_with_uncertainty(words,source,reverse,memory,bank,ablation_bank=None):
    raw,fixed,changes,num=repair_reversed_inputs([w[::-1] for w in words],source,reverse,memory,bank,ablation_bank)
    for c in changes:
        c['expected']=words[c['index']]
        c['corrected']=c['candidate']==words[c['index']]
    return raw,fixed,changes,num

def direct_uncertain_lexicon(raw,words,source,reverse,bank):
    from e109_reverse_recovery import tokenize_words
    inp=[w[::-1] for w in words]
    answers=list(raw)
    for start in range(0,len(words),256):
        x=tokenize_words(inp[start:start+256]);
        with torch.no_grad():prob,_,_=reverse(x,source.encoder.chars)
        for j,prior in enumerate(raw[start:start+256]):
            if prior in bank:continue
            options=[]
            for candidate in bank:
                if len(candidate)!=len(prior):continue
                mismatches=[k for k,(a,b) in enumerate(zip(candidate,prior)) if a!=b]
                if len(mismatches)!=1:continue
                p=mismatches[0]
                if float(prob[j,p,ord(prior[p])-96]) < REVERSE_UNCERTAINTY_GATE:
                    options.append(candidate)
            if len(options)==1:answers[start+j]=options[0]
    return answers


def scored(pred,words):
    return {'correct':sum(a==b for a,b in zip(pred,words)), 'total':len(words)}


def run():
    torch.set_num_threads(1)
    dev_words=make_fresh_words(270,113081)
    fresh=make_fresh_words(270,113082,exclude=dev_words)
    assert set(fresh).isdisjoint(dev_words)
    report={'experiment':'E113_CONFIRMATION_AFTER_RETROSPECTIVE_THRESHOLD','study':'zero training, frozen skill composition',
            'threshold':REVERSE_UNCERTAINTY_GATE,'memory_proposal_threshold':CONFIDENCE,
            'limitations':['0.75 threshold selected after observing first-pass historical/dev false corrections','fresh word types, but outcomes still inspected by developing agent','no E105 or accepted native Academy checkpoints'],
            'fresh_sha256':hashlib.sha256('\n'.join(fresh).encode()).hexdigest(), 'fresh_word_types':len(fresh),
            'results':[]}
    for seed in SEEDS:
        parents,hashes,_,known=load_parents(seed)
        source,recognizer,pos,reverse,router,cloze=parents
        snapshot=old_snapshot(parents,known)
        source2,memory,bank=load_memory(seed)
        assert fingerprint(source)==fingerprint(source2)
        orig_hashes={name:fingerprint(model) for name,model in zip(('source','recognizer','pos','reverse','router','cloze'),parents)}
        orig_hashes['memory']=fingerprint(memory)
        assert all(not p.requires_grad for m in (*parents,memory) for p in m.parameters())
        raw,combined,changes,num=corrected_with_uncertainty(fresh,source,reverse,memory,bank)
        lex=direct_uncertain_lexicon(raw,fresh,source,reverse,bank)
        shuffled=list(bank);random.Random(113177+seed).shuffle(shuffled)
        _,control,control_changes,_=corrected_with_uncertainty(fresh,source,reverse,memory,bank,ablation_bank=shuffled)
        assert_equal_snapshots(snapshot,old_snapshot(parents,known))
        assert orig_hashes=={name:fingerprint(model) for name,model in zip(('source','recognizer','pos','reverse','router','cloze'),parents)}|{'memory':fingerprint(memory)}
        one={'seed':seed,'old':scored(raw,fresh),'combined':scored(combined,fresh), 'lexicon':scored(lex,fresh),
             'shuffled_memory_ids':scored(control,fresh),'num_masks_considered':num,'changes':changes,
             'false_corrections':sum(c['expected']==c['old_output'] and not c['corrected'] for c in changes),
             'true_repairs':sum(c['expected']!=c['old_output'] and c['corrected'] for c in changes),'parents_unchanged':True}
        report['results'].append(one)
        print(seed,'old',one['old'],'combined',one['combined'],'masks',num,'changes',changes,flush=True)
    summary={k:sum(v[k]['correct'] for v in report['results']) for k in ('old','combined','lexicon','shuffled_memory_ids')}
    summary['total']=len(fresh)*len(SEEDS)
    summary['false_corrections']=sum(s['false_corrections'] for s in report['results'])
    summary['true_repairs']=sum(s['true_repairs'] for s in report['results'])
    report['summary']=summary
    (HERE/'confirmation.json').write_text(json.dumps(report,indent=2))
    return report

if __name__=='__main__':run()