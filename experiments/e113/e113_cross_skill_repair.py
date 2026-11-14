"""E113 research-only read-only cross-skill experiment.

Use E112's *already-trained* masked-word memory head to propose a one-letter
repair to a frozen E109 reverse-head output. Every previous weight is unchanged.

Important: a simple known-word lexicon can perform the same repair. There is
no new learned parameter, semantic understanding, or official Academy skill.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import random
import sys
from pathlib import Path
from collections import Counter

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
for rel in ('mentra_e112','mentra_e109'):
    p=ROOT/rel
    if not p.is_dir():raise FileNotFoundError('Missing actual saved parent experiment: '+str(p))
    sys.path.insert(0,str(p))

import torch
from e112_memory import load_memory, predict as masked_predict, FamiliarMemoryHead
from e112_missing_letters import load_parents, fingerprint, old_snapshot, assert_equal_snapshots, all_prior_word_forms, make_data as e112_data
from e109_reverse_recovery import prepare_dataset, predict_words

SEEDS=(1301,1302,1303)
CONFIDENCE=0.90  # Stage-A proposal threshold
REVERSE_UNCERTAINTY_GATE=0.75  # retrospective, chosen after observing first-pass false repairs


def state_signature(models):
    return {name:fingerprint(model) for name,model in models.items()}


def proposals_from_memory(observed,source,memory,bank,confidence=CONFIDENCE,label_bank=None):
    """Infer without the correct answer. Nearest known word is NOT supplied.

    Only one masked position is considered. The frozen memory head must itself
    output a label whose spelling matches all other visible positions.
    Require a unique confident candidate or abstain.
    """
    target_bank=label_bank or bank
    answers=list(observed)
    actions=[None]*len(observed)
    generated=[]
    owners=[]
    bankset=set(bank)
    for wi,s in enumerate(observed):
        if s in bankset or not (4<=len(s)<=12) or not s.isascii() or not s.isalpha():continue
        for pos in range(len(s)):
            generated.append(s[:pos]+'_'+s[pos+1:])
            owners.append((wi,pos))
    votes=[[] for _ in observed]
    for start in range(0,len(generated),256):
        patterns=generated[start:start+256]
        # Query the FROZEN neural model, no optimizer, no gradients.
        with torch.no_grad():
            batch, conf=masked_predict(memory,source,patterns,bank)
        for ix,(w,c) in enumerate(zip(batch,conf)):
            owner,pos=owners[start+ix]
            original=observed[owner]
            if label_bank is not None:
                w=target_bank[bank.index(w)]
            if c < confidence or w==original or len(w)!=len(original):continue
            if all(j==pos or a==b for j,(a,b) in enumerate(zip(original,w))):
                votes[owner].append((w,float(c),pos))
    for i,items in enumerate(votes):
        unique={item[0] for item in items}
        if len(unique)==1:
            suggestion=next(iter(unique))
            answers[i]=suggestion
            actions[i]={'old':observed[i],'new':suggestion,'confidence':max(x[1] for x in items),'masked_position':items[0][2]}
    return answers,actions


def with_uncertainty_gate(reversed_inputs, old_outputs, proposed, actions, source, reverse,
                          threshold=REVERSE_UNCERTAINTY_GATE):
    """Only accept E112 repair where the older E109 model was uncertain.

    This uses no gold targets but was chosen after inspecting Stage-A errors;
    it is a development repair, NOT a preregistered blind-model selection.
    """
    if not (len(reversed_inputs)==len(old_outputs)==len(proposed)==len(actions)):
        raise ValueError('Input-output length mismatch')
    from e109_reverse_recovery import tokenize_words
    accepted=list(old_outputs)
    accepted_details=[None]*len(old_outputs)
    indices=[i for i,act in enumerate(actions) if act is not None]
    for first in range(0,len(indices),256):
        batch=indices[first:first+256]
        x=tokenize_words([reversed_inputs[i] for i in batch])
        with torch.no_grad():p,_,_=reverse(x,source.encoder.chars)
        for j,ix in enumerate(batch):
            pos=actions[ix]['masked_position']
            char=old_outputs[ix][pos]
            old_conf=float(p[j,pos,ord(char)-96].item())
            if old_conf<threshold:
                accepted[ix]=proposed[ix]
                accepted_details[ix]={**actions[ix],'reversal_old_char_confidence':round(old_conf,6)}
    return accepted,accepted_details


def lexicon_baseline(observed,bank):
    out=[]
    for word in observed:
        if word in bank:
            out.append(word);continue
        compatible=[w for w in bank if len(w)==len(word) and sum(a!=b for a,b in zip(w,word))==1]
        out.append(compatible[0] if len(compatible)==1 else word)
    return out


def make_fresh_words(count=270,seed=113081,exclude=()):
    """Fixed fresh types, explicitly outside E112 and all previous word sets."""
    import cmudict
    used=all_prior_word_forms()
    d,_=e112_data(112031)
    used.update(w for seq in d.values() for w in seq)
    used.update(exclude)
    candidates={w.lower() for w in cmudict.words() if w.isascii() and w.isalpha() and 4<=len(w)<=12 and w.lower() not in used}
    bylen={n:[] for n in range(4,13)}
    for w in candidates:bylen[len(w)].append(w)
    rng=random.Random(seed)
    chosen=[]
    for n in range(4,13):
        words=sorted(bylen[n]);rng.shuffle(words)
        chosen+=words[:count//9]
    assert len(chosen)==count and len(set(chosen))==count
    assert set(chosen).isdisjoint(used)
    return sorted(chosen)


def judge(words,raw,neural,lex,ablation,changes):
    assert len(words)==len(raw)==len(neural)==len(lex)==len(ablation)
    total=len(words)
    tally={name:{'correct':sum(a==b for a,b in zip(pred,words)),
                 'total':total} for name,pred in [('old_reverse',raw),('neural_reuse',neural),('unique_lexicon',lex),('shuffled_word_ids',ablation)]}
    for stat in tally.values():stat['accuracy']=round(stat['correct']/total,6) if total else None
    cases=[]
    for word,prior,joined,direct,shuf,action in zip(words,raw,neural,lex,ablation,changes):
        if prior!=word or joined!=prior or direct!=prior or shuf!=prior:
            cases.append({'word':word,'reversed_input':word[::-1],'old_reverse':prior,
                          'neural_reuse':joined,'lexicon':direct,'shuffled_word_ids':shuf,
                          'neural_changed':prior!=joined,'old_correct':prior==word,
                          'now_correct':joined==word,'neural_repair':action})
    return {'scores':tally,
            'neural_changed':sum(a!=b for a,b in zip(raw,neural)),
            'neural_fixed':sum(a!=y and b==y for a,b,y in zip(raw,neural,words)),
            'neural_broke':sum(a==y and b!=y for a,b,y in zip(raw,neural,words)),
            'lexicon_fixed':sum(a!=y and b==y for a,b,y in zip(raw,lex,words)),
            'lexicon_broke':sum(a==y and b!=y for a,b,y in zip(raw,lex,words)),
            'examples':cases[:25],'all_noteworthy':cases}


def one_seed(seed,fresh):
    parents,hashes,_,known=load_parents(seed)
    source,recognizer,pos,reverse,router,cloze=parents
    old=old_snapshot(parents,known)
    src2,memory,bank=load_memory(seed)
    assert fingerprint(source)==fingerprint(src2)
    signatures=state_signature({name:m for name,m in zip(('source','recognizer','pos','reverse','router','cloze'),parents)}|{'memory':memory})
    assert signatures['source']==hashes['source']
    assert all(not p.requires_grad for m in (*parents,memory) for p in m.parameters())
    data,_=prepare_dataset(81109+seed-1301)
    # Fixed permutation of the learned output labels, a label-semantic ablation.
    perm=list(range(len(bank)));random.Random(113177+seed).shuffle(perm)
    wrong_bank=[bank[x] for x in perm]
    datasets={
        'prior_heldout_real':data['heldout_real'],
        'prior_heldout_nonce':data['heldout_nonce'],
        'fresh_lexical_types':fresh,
    }
    out={'seed':seed,'parent_hashes':signatures,'bank_size':len(bank),'datasets':{},'all_previous_outputs_unchanged':True}
    for name,words in datasets.items():
        inputs=[x[::-1] for x in words]
        raw=predict_words(reverse,source,inputs)
        neural,actions=proposals_from_memory(raw,source,memory,bank)
        gated,gated_actions=with_uncertainty_gate(inputs,raw,neural,actions,source,reverse)
        control=lexicon_baseline(raw,bank)
        lex_proposals=[{'masked_position':next(j for j,(a,b) in enumerate(zip(x,y)) if a!=b)} if x!=y else None for x,y in zip(raw,control)]
        lex_gated,_=with_uncertainty_gate(inputs,raw,control,lex_proposals,source,reverse)
        ablation,_=proposals_from_memory(raw,source,memory,bank,label_bank=wrong_bank)
        results=judge(words,raw,neural,control,ablation,actions)
        results['gated']=judge(words,raw,gated,lex_gated,ablation,gated_actions)
        out['datasets'][name]=results
    assert signatures==state_signature({name:m for name,m in zip(('source','recognizer','pos','reverse','router','cloze'),parents)}|{'memory':memory})
    assert_equal_snapshots(old,old_snapshot(parents,known))
    return out


def run(output=None,fresh_count=270):
    torch.set_num_threads(1)
    fresh=make_fresh_words(count=fresh_count)
    report={'experiment':'E113_READ_ONLY_CROSS_SKILL_REVERSAL_REPAIR',
            'hypothesis':'E112 frozen masked word memory can rescue previously wrong E109 reverse outputs on stored words',
            'caveat':'NO NEW TRAINING: orchestrated learned components with hardcoded one-position search and confidence threshold; NOT autonomous skill acquisition',
            'confidence_threshold':CONFIDENCE,
            'reversal_uncertainty_gate':REVERSE_UNCERTAINTY_GATE,
            'retrospective_tuning':True,
            'word_bank_has_historical_failure_targets':True,
            'fresh_words_data_source':'offline cmudict, all earlier E106-E112 word exposures excluded',
            'fresh_test_ids_sha256':hashlib.sha256('\n'.join(fresh).encode()).hexdigest(),
            'fresh_words_count':len(fresh),
            'seeds':[]}
    for seed in SEEDS:
        result=one_seed(seed,fresh)
        report['seeds'].append(result)
        print('SEED',seed,[(name,v['scores']['old_reverse']['correct'],v['scores']['neural_reuse']['correct'],v['neural_fixed'],v['neural_broke']) for name,v in result['datasets'].items()],flush=True)
    summary={}
    for key in ('prior_heldout_real','prior_heldout_nonce','fresh_lexical_types'):
        summary[key]={}
        for s in ('old_reverse','neural_reuse','unique_lexicon','shuffled_word_ids'):
            correct=sum(seed['datasets'][key]['scores'][s]['correct'] for seed in report['seeds'])
            total=sum(seed['datasets'][key]['scores'][s]['total'] for seed in report['seeds'])
            summary[key][s]={'correct':correct,'total':total,'accuracy':round(correct/total,6)}
        for s in ('neural_fixed','neural_broke','neural_changed','lexicon_fixed','lexicon_broke'):
            summary[key][s]=sum(seed['datasets'][key][s] for seed in report['seeds'])
        summary[key]['uncertainty_gate']={}
        for s in ('old_reverse','neural_reuse','unique_lexicon','shuffled_word_ids'):
            correct=sum(seed['datasets'][key]['gated']['scores'][s]['correct'] for seed in report['seeds'])
            total=sum(seed['datasets'][key]['gated']['scores'][s]['total'] for seed in report['seeds'])
            summary[key]['uncertainty_gate'][s]={'correct':correct,'total':total,'accuracy':round(correct/total,6)}
        for s in ('neural_fixed','neural_broke','neural_changed','lexicon_fixed','lexicon_broke'):
            summary[key]['uncertainty_gate'][s]=sum(seed['datasets'][key]['gated'][s] for seed in report['seeds'])
    report['summary']=summary
    if output:
        path=Path(output);path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps(report,indent=2))
    return report

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--output',default=str(HERE/'report.json'));a.add_argument('--fresh-count',type=int,default=270)
    args=a.parse_args();run(args.output,args.fresh_count)