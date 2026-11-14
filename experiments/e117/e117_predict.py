"""Demo: frozen E116 detection + trained E117 candidate + source verifier.
No teacher answers in the prediction path. COPY remains untouched.
"""
from e117_open_vocabulary_repair import *
from e116_genuine_error_detector import feature_from_prob

def predict(input_word,operation='REVERSE',parent_seed=1302,gate_seed=1301):
    input_word=input_word.strip().lower();operation=operation.strip().upper()
    if not (input_word.isascii() and input_word.isalpha() and 4<=len(input_word)<=12):
        raise ValueError('E117 accepts ASCII alphabetic single words of 4–12 chars')
    if operation=='COPY':return {'instruction':operation,'input':input_word,'output':input_word,'help_requested':False}
    if operation!='REVERSE':raise ValueError('Only COPY or REVERSE is supported')
    parents,_,_,_=load_parents(parent_seed);src,rev=parents[0],parents[3]
    x=tokenize_words([input_word])
    with torch.no_grad():probs,_,_=rev(x,src.encoder.chars)
    previous=decode_ids(probs[0,:len(input_word)].argmax(-1));feat=feature_from_prob(probs[0],previous)
    ck=torch.load(ROOT/'mentra_e116'/'results'/f'learned_error_gate_{gate_seed}.pt',weights_only=True,map_location='cpu')
    gate=NaturalErrorGate();gate.load_state_dict(ck['state']);gate.eval().requires_grad_(False)
    assert fingerprint(gate)==ck['fingerprint']
    with torch.no_grad():risk=float(gate(torch.tensor(feat[None,:],dtype=torch.float32)).sigmoid().item())
    ask=risk>=ck['threshold'];candidate=None;verified=False;output=previous
    if ask:
        new=load_new(parent_seed)
        candidate=predict_words(new,src,[input_word])[0]
        output,verified=verify_repair(input_word,previous,candidate)
    return {'instruction':operation,'input':input_word,'E109_output':previous,
            'estimated_error_risk':round(risk,6),'help_requested':bool(ask),
            'E117_candidate':candidate,'source_verified':bool(verified),'output':output}

if __name__=='__main__':
    import argparse
    x=argparse.ArgumentParser();x.add_argument('input_word');x.add_argument('--instruction',default='REVERSE');x.add_argument('--parent-seed',type=int,choices=SEEDS,default=1302);x.add_argument('--gate-seed',type=int,choices=SEEDS,default=1301)
    a=x.parse_args();print(json.dumps(predict(a.input_word,a.instruction,a.parent_seed,a.gate_seed),indent=2))