"""Use saved E114 learned gate with frozen E109 reverse and E112 memory; no gold input."""
from __future__ import annotations
import argparse,json,torch
from pathlib import Path
from e114_help_router import (
 HERE,SEEDS,LearnedHelpRouter,scores,base_features,candidate_features,
 load_parents,load_memory,proposals_from_memory,fingerprint)
from e109_reverse_recovery import tokenize_words,decode_ids


def answer(word,seed=1301):
    if seed not in SEEDS:raise ValueError('Unknown lineage seed')
    if not word.isalpha() or not word.isascii() or not 4<=len(word)<=12 or not word.islower():
        raise ValueError('Use a lowercase a-z input of 4–12 characters')
    src,_,_,rev,_,_=load_parents(seed)[0]
    src2,memory,bank=load_memory(seed)
    if fingerprint(src2)!=fingerprint(src):raise ValueError('Mismatched source checkpoint')
    cp=torch.load(HERE/'results'/f'seed_{seed}'/'learned_help_gate.pt',weights_only=True)
    if cp['seed']!=seed:raise ValueError('Wrong gate seed')
    gate=LearnedHelpRouter();gate.load_state_dict(cp['gate_state'],strict=True)
    if fingerprint(gate)!=cp['fingerprint']:raise ValueError('Gate tamper detected')
    gate.eval().requires_grad_(False)
    with torch.no_grad():p,_,_=rev(tokenize_words([word]),src.encoder.chars)
    p=p[0]
    initial=decode_ids(p[:len(word)].argmax(-1))
    suggested,actions=proposals_from_memory([initial],src,memory,bank)
    act=actions[0];cand=suggested[0] if act else None
    record={'observed':initial,'chosen_probs':[float(p[k,ord(initial[k])-96]) for k in range(len(word))],
            'best_probs':[float(p[k].max()) for k in range(len(word))],
            'is_in_bank':initial in bank,'candidate':cand,'proposal':act,'token_probs':p[:len(word)].tolist()}
    record['ask_features']=base_features(record)
    record['accept_features']=base_features(record)+candidate_features(record)
    pa,pb=scores(gate,[record]);ask=pa[0]>=cp['help_threshold'];accept=ask and act is not None and pb[0]>=cp['accept_threshold']
    return {'reversed_input':word,'frozen_E109_output':initial,'frozen_E112_suggestion':cand,
       'gate_asks_for_help':ask,'gate_accepts_suggestion':accept,'help_score':round(pa[0],5),
       'accept_score':round(pb[0],5),'final_output':cand if accept else initial,
       'note':'E114 trained decision model, no correct target passed to inference.'}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('input',help='text to reverse');p.add_argument('--seed',type=int,default=1301)
    a=p.parse_args();torch.set_num_threads(1)
    print(json.dumps(answer(a.input,a.seed),indent=2))