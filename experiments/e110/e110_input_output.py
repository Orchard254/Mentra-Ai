"""E110 research: learn INPUT+INSTRUCTION -> OUTPUT on a frozen E106/E108/E109 surrogate.

Training supplies only (instruction string, input word, output word) examples.
A new neural controller chooses between the supplied COPY input path and the
previously trained, frozen E109 REVERSE word module. It does not learn COPY,
REVERSE, natural-language semantics, or a general output alphabet from scratch.
Not an accepted Academy F1/F4 checkpoint; E105 originals remain unavailable.
"""
from __future__ import annotations
import argparse, hashlib, json, os, random, sys, time, platform
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
E109=ROOT/'mentra_e109'
if not (E109/'e109_reverse_recovery.py').exists(): E109=ROOT/'e109'
if not (E109/'e109_reverse_recovery.py').exists():raise FileNotFoundError('Must restore E109 parent experiment, not initialize new parent')
sys.path.insert(0,str(E109))
from e109_reverse_recovery import (load_parent,ReversalPointer,prepare_dataset, fingerprint,sha_file,
                                  tokenize_words,decode_ids,predict_words,snapshot_old,MAX_LEN,
                                  E106,E108,corpus)

TRAIN_COMMANDS={
 'COPY':['COPY','COPY WORD','COPY LETTERS','KEEP SAME','REPEAT WORD','WRITE SAME','DO NOT CHANGE','PRESERVE WORD'],
 'REVERSE':['REVERSE','REVERSE WORD','REVERSE LETTERS','WRITE BACKWARDS','BACKWARDS','FLIP LETTERS','INVERT ORDER','READ BACKWARDS'],
}
# Deliberately distinct from training; not used for selection or optimization.
HELDOUT_COMPOSITIONS={
 'COPY':['COPY THE WORD','REPEAT THE LETTERS','PRESERVE LETTERS','WRITE WORD SAME'],
 'REVERSE':['REVERSE THE WORD','FLIP THE LETTERS','WRITE WORD BACKWARDS','INVERT LETTERS'],
}
# Synonyms contain no exact trained action phrase. Zero-shot is not expected.
HELDOUT_SYNONYMS={
 'COPY':['ECHO','DUPLICATE','TRANSCRIBE'],
 'REVERSE':['MIRROR','SPELL FROM THE END','TURN THE STRING AROUND'],
}
# Contradictions probe an important compositional failure mode.
HELDOUT_NEGATION={
 'COPY':['DO NOT REVERSE','NEVER WRITE BACKWARDS'],
 'REVERSE':['DO NOT COPY','NEVER KEEP SAME'],
}
TASKS=('COPY','REVERSE')
CHARSET='ABCDEFGHIJKLMNOPQRSTUVWXYZ '
MAP={c:i+1 for i,c in enumerate(CHARSET)}
MAX_CMD=36


def command_tokens(commands):
    for cmd in commands:
        if not 1<=len(cmd)<=MAX_CMD or any(c not in MAP for c in cmd):
            raise ValueError('Invalid command: '+repr(cmd))
    return torch.tensor([[MAP[c] for c in command]+[0]*(MAX_CMD-len(command)) for command in commands],dtype=torch.long)


class InputOutputRouter(nn.Module):
    """Neural instruction encoder, returns P(COPY),P(REVERSE). No labels at inference."""
    def __init__(self,width=16,hidden=20):
        super().__init__()
        self.chars=nn.Embedding(len(MAP)+1,width,padding_idx=0)
        self.net=nn.GRU(width,hidden,batch_first=True,bidirectional=True)
        self.classifier=nn.Linear(hidden*2,2)

    def forward(self,cmd_ids):
        lens=(cmd_ids!=0).sum(-1)
        if torch.any(lens<1):raise ValueError('Empty command')
        x=self.chars(cmd_ids)
        packed=nn.utils.rnn.pack_padded_sequence(x,lens.cpu(),batch_first=True,enforce_sorted=False)
        _,h=self.net(packed)
        return self.classifier(torch.cat([h[-2],h[-1]],-1))


def load_frozen(seed=1301):
    parents,hashes,parent_files,known=load_parent(seed)
    revfile=E109/'results'/f'seed_{seed}'/'frozen_reverse_head.pt'
    a=torch.load(revfile,map_location='cpu',weights_only=True)
    if not a['scope'].startswith('E109 reversal correction ONLY on E106 surrogate') or a['seed']!=seed:
        raise ValueError('Wrong E109 parent lineage')
    if a['parent_state_hashes']!=hashes:
        raise ValueError('E109 parent lineage hash mismatch')
    reverse=ReversalPointer();reverse.load_state_dict(a['state_dict'],strict=True)
    if fingerprint(reverse)!=a['learned_head_hash']:
        raise ValueError('Saved reverse head corrupted')
    reverse.eval()
    for p in reverse.parameters():p.requires_grad_(False)
    models=(*parents,reverse)
    hashes={**hashes,'reverse':a['learned_head_hash']}
    files={**parent_files,'reverse':sha_file(revfile)}
    if any(p.requires_grad for model in models for p in model.parameters()):
        raise AssertionError('Parent not frozen')
    return models,hashes,files,known


def make_data(data_seed=91010):
    """E110 test words disjoint from all E109 train/dev/test/nonce words for 3 runs."""
    import cmudict
    used=set()
    for prior_seed in (81109,81110,81111):
        sets,_=prepare_dataset(prior_seed)
        for subset in sets.values():used.update(subset)
    candidates=sorted({w.lower() for w in cmudict.words() if w.isascii() and w.isalpha() and
                       4<=len(w)<=MAX_LEN and w.lower() not in used and w!=w[::-1]})
    rng=random.Random(data_seed)
    groups={n:[] for n in range(4,MAX_LEN+1)}
    for word in candidates:groups[len(word)].append(word)
    train,dev,test=[],[],[]
    for n in groups:
        words=groups[n]
        rng.shuffle(words)
        assert len(words)>=70
        train.extend(words[:30]);dev.extend(words[30:36]);test.extend(words[36:51])
    # Fresh invented strings, disjoint from any previous E109 nonce strings.
    excluded=used|set(train+dev+test);nonce=[]
    for n in groups:
        sample=set()
        while len(sample)<12:
            word=''.join(rng.choices('abcdefghijklmnopqrstuvwxyz',k=n))
            if word not in excluded and word not in sample and word!=word[::-1]:sample.add(word)
        nonce.extend(sorted(sample));excluded.update(sample)
    for arr in (train,dev,test,nonce):arr.sort()
    assert len(set(train+dev+test+nonce))==len(train+dev+test+nonce)
    return {'train':train,'dev':dev,'heldout_real':test,'heldout_nonce':nonce},{'source':'cmudict 1.1.3 and generated nonce strings','E109_prior_excluded_seeds':[81109,81110,81111],'seed':data_seed}


def frozen_outputs(source,reverse,words):
    """Return two possible outputs. No gradient can flow to frozen learned reverse."""
    x=tokenize_words(words)
    with torch.no_grad():
        rev_probs,_,_=reverse(x,source.encoder.chars)
        copy_probs=F.one_hot(x,27).float()
    return x,copy_probs,rev_probs


def loss_for_batch(router,commands,inputs,targets,source,reverse):
    # Only generated output strings supervise this. No explicit action-label loss.
    _,copy,rev=frozen_outputs(source,reverse,inputs)
    gate=router(command_tokens(commands)).softmax(-1)
    predicted=gate[:,0,None,None]*copy+gate[:,1,None,None]*rev
    gold=tokenize_words(targets)
    mask=gold>0
    got=predicted.gather(-1,gold.unsqueeze(-1)).squeeze(-1).clamp_min(1e-9)
    return -got.log()[mask].mean()


def use_router(router,source,reverse,commands,words):
    if len(commands)!=len(words):raise ValueError('Inputs mismatch')
    _,copy,rev=frozen_outputs(source,reverse,words)
    with torch.no_grad():
        gate=router(command_tokens(commands)).softmax(-1)
        mix=gate[:,0,None,None]*copy+gate[:,1,None,None]*rev
        predictions=mix.argmax(-1)
    return [decode_ids(p[:len(word)]) for p,word in zip(predictions,words)],gate.argmax(-1).tolist()


def evaluate(router,source,reverse,words,commands,show=6):
    samples=[(mode,cmd,w,w if mode=='COPY' else w[::-1]) for mode in TASKS for cmd in commands[mode] for w in words]
    # Batching limits CPU memory for larger word × command sets.
    correct=0;routes=0;examples=[];failures=[];per_mode={k:{'correct':0,'total':0} for k in TASKS}
    for start in range(0,len(samples),512):
        chunk=samples[start:start+512]
        pred,ops=use_router(router,source,reverse,[s[1] for s in chunk],[s[2] for s in chunk])
        for (mode,cmd,w,target),out,op in zip(chunk,pred,ops):
            ok=out==target;correct+=int(ok);routes+=int(op==TASKS.index(mode))
            per_mode[mode]['correct']+=int(ok);per_mode[mode]['total']+=1
            obj={'command':cmd,'input':w,'expected':target,'output':out,'correct':ok}
            if len(examples)<show:examples.append(obj)
            if not ok and len(failures)<18:failures.append(obj)
    total=len(samples)
    return {'correct':correct,'total':total,'accuracy':round(correct/total,6),'route_accuracy':round(routes/total,6),
            'per_mode':per_mode,'examples':examples,'sample_failures':failures}


def learned_param_count(model):return sum(p.numel() for p in model.parameters())


def run(seed=1301,data_seed=91010,steps=350,output_dir=None):
    torch.set_num_threads(1)
    since=time.perf_counter()
    parents,parent_hashes,parent_files,known=load_frozen(seed)
    source,recognition,pos,reverse=parents
    reference=snapshot_old(source,recognition,pos,known)
    # Protect a heldout reversal probe from incidental mutation as well.
    probe=['licnep','nedrag','elppa','etaluclac']
    orig_reverse=predict_words(reverse,source,probe)
    data,origin=make_data(data_seed)
    rng=random.Random(seed+data_seed)
    torch.manual_seed(seed+110)
    router=InputOutputRouter();opt=torch.optim.Adam(router.parameters(),lr=0.008)
    before_router=fingerprint(router)
    words=data['train']
    batch_size=80
    for step in range(steps):
        modes=[TASKS[rng.randrange(2)] for _ in range(batch_size)]
        sample_words=[words[rng.randrange(len(words))] for _ in range(batch_size)]
        cmds=[rng.choice(TRAIN_COMMANDS[m]) for m in modes]
        targets=[w if m=='COPY' else w[::-1] for m,w in zip(modes,sample_words)]
        loss=loss_for_batch(router,cmds,sample_words,targets,source,reverse)
        opt.zero_grad();loss.backward();opt.step()
    router.eval()
    for p in router.parameters():p.requires_grad_(False)
    if fingerprint(router)==before_router:raise AssertionError('Controller parameters did not learn')
    probes={'trained_command_new_real_words':evaluate(router,source,reverse,data['heldout_real'],TRAIN_COMMANDS),
            'trained_command_new_nonce':evaluate(router,source,reverse,data['heldout_nonce'],TRAIN_COMMANDS),
            'compositional_command_new_real':evaluate(router,source,reverse,data['heldout_real'],HELDOUT_COMPOSITIONS),
            'unseen_synonyms_new_real':evaluate(router,source,reverse,data['heldout_real'],HELDOUT_SYNONYMS),
            'negated_commands_new_real':evaluate(router,source,reverse,data['heldout_real'],HELDOUT_NEGATION)}
    # Fair simple baselines: always copy, always reverse; hard-coded oracle route.
    rev=predict_words(reverse,source,data['heldout_real'])
    correct_reverse=sum(p==w[::-1] for w,p in zip(data['heldout_real'],rev))
    # The E109 learned head is asked to reverse forward words (as trained for arbitrary strings).
    # Baseline totals are balanced across COPY and REVERSE by definition.
    baselines={'constant_COPY_on_balanced_tasks':0.5,
               'constant_REVERSE_on_balanced_tasks':round(correct_reverse/(len(rev)*2),6),
               'oracle_instruction_router_with_frozen_E109':round((len(rev)+correct_reverse)/(len(rev)*2),6),
               'direct_python_copy_or_reverse':1.0,
               'pretrained_reverse_correct_on_forward_inputs':correct_reverse}
    after=snapshot_old(source,recognition,pos,known)
    assert all(torch.equal(reference[k],after[k]) for k in reference)
    assert orig_reverse==predict_words(reverse,source,probe)
    assert all(fingerprint(m)==h for m,h in zip(parents,[parent_hashes[k] for k in ('source','recognizer','pos','reverse')]))
    assert not any(p.requires_grad for m in (*parents,router) for p in m.parameters())
    directory=Path(output_dir or HERE/'results')/f'seed_{seed}';directory.mkdir(parents=True,exist_ok=True)
    checkpoint=directory/'frozen_input_output_router.pt'
    torch.save({'scope':'E110 conditional input/output router; E106 surrogate E108 POS E109 reverse',
                'seed':seed,'data_seed':data_seed,'state_dict':router.state_dict(),
                'parent_hashes':parent_hashes,'parent_files':parent_files,
                'router_hash':fingerprint(router),'train_word_digest':hashlib.sha256('\n'.join(words).encode()).hexdigest(),
                'training_commands':TRAIN_COMMANDS},checkpoint)
    saved=torch.load(checkpoint,weights_only=True,map_location='cpu');restored=InputOutputRouter();restored.load_state_dict(saved['state_dict'],strict=True)
    restored.eval();assert fingerprint(restored)==saved['router_hash']
    pp=['COPY','REVERSE','KEEP SAME','READ BACKWARDS'];ww=['pencil','pencil','garden','garden']
    assert use_router(router,source,reverse,pp,ww)==use_router(restored,source,reverse,pp,ww)
    record={'experiment':'E110_INPUT_INSTRUCTION_OUTPUT_ROUTER','seed':seed,'data_seed':data_seed,
            'steps':steps,'batch_size':batch_size,'new_trainable_parameters':learned_param_count(router),
            'frozen_parent_parameters':sum(learned_param_count(m) for m in parents),
            'old_weights_and_outputs_unchanged':True,'parent_hashes':parent_hashes,
            'parent_files_sha256':parent_files,'router_hash':fingerprint(router),
            'checkpoint_sha256':sha_file(checkpoint),'dataset_sizes':{k:len(v) for k,v in data.items()},
            'dataset':origin,'evaluations':probes,'baselines':baselines,
            'example_interactive':{'prompt':list(zip(pp,ww)),'model_outputs':use_router(router,source,reverse,pp,ww)[0]},
            'elapsed_seconds':round(time.perf_counter()-since,2),'torch':torch.__version__,'python':platform.python_version(),
            'limitations':['Surrogate research weights; NOT E105 or official Academy continuing learner',
                'Architecture directly supplies COPY and learned E109 REVERSE paths; only router is trained',
                'Commands and input word are separately delimited fields, not parsed from arbitrary text',
                'Training uses correct output strings, not explicit mode labels',
                'Unseen word tests exclude all E109 real/nonce sets but lengths 4-12 overlap',
                'Unseen paraphrase/negation trials are diagnostic, not guaranteed semantic transfer',
                'Synthetic words and instructions, no audio/visual/grounded meaning',
                'No independently held sealed examination and no claim of general-purpose NLP']}
    (directory/'report.json').write_text(json.dumps(record,indent=2)+'\n')
    return record


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int,default=1301)
    p.add_argument('--data-seed',type=int,default=91010)
    p.add_argument('--steps',type=int,default=350)
    p.add_argument('--output-dir',default=str(HERE/'results'))
    a=p.parse_args();r=run(a.seed,a.data_seed,a.steps,a.output_dir)
    print(json.dumps({'seed':a.seed,'new_parameters':r['new_trainable_parameters'],'elapsed':r['elapsed_seconds'],
                      'scores':{k:round(v['accuracy']*100,2) for k,v in r['evaluations'].items()}},indent=2))
if __name__=='__main__':main()