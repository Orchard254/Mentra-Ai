"""New E115 confirmation words. HEAD WEIGHTS AND THRESHOLDS MUST EXIST BEFORE THIS RUN.

This is an author-generated after-protocol exam; not sealed external blinded.
Replicate across three E106 surrogate checkpoints, count both induced and natural.
"""
from __future__ import annotations
import sys,random,json,hashlib,collections
from pathlib import Path
DIR=Path(__file__).resolve().parent
sys.path.insert(0,str(DIR))
from e115_feedback_gate import *
from e115_direct_feedback import DirectFeedback,direct_scores,direct_apply
from e114_help_router import LearnedHelpRouter,scores as oldscores
from e113_cross_skill_repair import make_fresh_words


def new_words(bank,used):
    import cmudict
    ban=set(used)|set(bank)
    # All prior E114 train/dev/test and confirmation OOV are excluded.
    real=make_fresh_words(270,seed=115771,exclude=ban)
    ban.update(real)
    near=[]
    allreal=sorted({w.lower() for w in cmudict.words() if w.isascii() and w.isalpha() and 4<=len(w)<=12 and w.lower() not in ban})
    pat=collections.defaultdict(set)
    for base in bank:
        for i in range(len(base)):pat[(len(base),base[:i]+'_'+base[i+1:])].add(base)
    for w in allreal:
        related=set()
        for i in range(len(w)):related.update(pat[(len(w),w[:i]+'_'+w[i+1:])])
        if len(related)==1:near.append(w)
    rr=random.Random(115771)
    rr.shuffle(near)
    near=sorted(near[:80])
    assert len(near)>=40
    assert set(real).isdisjoint(near)
    assert set(real+near).isdisjoint(used)
    return real,near

def frozen_inference(seed,groups):
    _,_,bank=load_memory(seed)
    _,parents,mods,snap,fps,bankset,known=produce_rows(seed,choose_word_splits(bank))
    src,rev,mem=parents[0],parents[3],mods['memory']
    two=torch.load(DIR/'results'/f'seed_{seed}'/'feedback_gate.pt',weights_only=True)
    two_net=FeedbackGate();two_net.load_state_dict(two['state']);two_net.eval().requires_grad_(False)
    direct=torch.load(DIR/'results_direct'/f'seed_{seed}'/'direct_feedback.pt',weights_only=True)
    direct_net=DirectFeedback();direct_net.load_state_dict(direct['state']);direct_net.eval().requires_grad_(False)
    prev=torch.load(DIR.parent/'mentra_e114'/'results'/f'seed_{seed}'/'learned_help_gate.pt',weights_only=True)
    prior=LearnedHelpRouter();prior.load_state_dict(prev['gate_state']);prior.eval().requires_grad_(False)
    out={}
    for j,(name,words) in enumerate(groups.items()):
        # 1 untouched greedy result and 3 independently seeded token corruptions.
        rows=generated_decodes(words,src,rev,115950+seed*5+j,aug_known=0,aug_oov=3,bank=bankset)
        add_memory_proposals(rows,src,mem,bank)
        ps={}
        pred,met,_=apply(rows,two_net,two['request_threshold'],two['accept_threshold'])
        ps['two_gate']=met
        pred2,met2=direct_apply(rows,direct_scores(direct_net,rows),direct['threshold'])
        ps['direct']=met2
        a,b=oldscores(prior,rows)
        x,q,c=apply_policy(rows,a,b,prev['help_threshold'],prev['accept_threshold'])
        ps['E114']=evaluate(rows,x,q,c)
        ps|=baselines(rows)
        # natural greedy subset, which has NOT been deliberately corrupted.
        actual=[r for r in rows if r['kind']=='greedy']
        natural_orig=[r['observed'] for r in actual]
        actual_pred=[pred[k] for k,r in enumerate(rows) if r['kind']=='greedy']
        nat_direct=[pred2[k] for k,r in enumerate(rows) if r['kind']=='greedy']
        ps['greedy_breakdown']={'unchanged':evaluate(actual,natural_orig),
                                'two_gate':evaluate(actual,actual_pred),
                                'direct':evaluate(actual,nat_direct)}
        out[name]={'words':len(words),'rows':len(rows),'sha256':sha_json(words),'scores':ps,
                  'naturally_wrong_examples':[{'gold':r['gold'],'old':r['observed'],'two_gate':a,'direct':b}
                      for r,a,b in zip(actual,actual_pred,nat_direct) if r['gold']!=r['observed']][:30]}
    assert fps=={n:fingerprint(m) for n,m in mods.items()}
    assert_equal_snapshots(snap,old_snapshot(parents,known))
    return out

def run():
    torch.set_num_threads(1)
    seeds=(1301,1302,1303)
    _,_,bank=load_memory(1301)
    prior=choose_word_splits(bank)
    used=set().union(*[set(prior[g][t]) for g in prior for t in prior[g]])
    real,near=new_words(bank,used)
    grouped={'new_real':real,'new_one_edit_near_bank':near}
    result={'purpose':'E115 independent-of-training fresh author confirmation for new word types',
            'note':'Not sealed blind: words chosen by current researcher. Models and thresholds were trained/saved before confirmation.',
            'splits':{k:{'count':len(v),'sha256':sha_json(v)} for k,v in grouped.items()},
            'seeds':{}}
    for seed in seeds:
        result['seeds'][str(seed)]=frozen_inference(seed,grouped)
        print('E115 confirmation seed',seed,flush=True)
        for group in grouped:
            s=result['seeds'][str(seed)][group]['scores']
            print(group,'E113',s['e113_fixed_gate'],'E114',s['E114'],'E115 two',s['two_gate'],'direct',s['direct'],flush=True)
    (DIR/'new_confirmation.json').write_text(json.dumps(result,indent=2))
    (DIR/'new_confirmation_words.json').write_text(json.dumps(grouped,indent=2))
    return result

if __name__=='__main__':run()