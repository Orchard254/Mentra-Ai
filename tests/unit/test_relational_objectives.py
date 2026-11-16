"""Decision emphasis, paired gradient signals, unchanged native decoding and split isolation."""

import pytest
import torch
from torch.nn import functional as F

from mentra.data.primitives import build_comparisons, item, solve
from mentra.inference.language import sample, sample_many
from mentra.training.relational import comparison_objective


def test_decision_weighting_and_pair_gradients():
    torch.manual_seed(1)
    logits=torch.randn(4,5,12,requires_grad=True)
    targets=torch.tensor([[0,0,4,6,2],[0,0,5,7,2],[0,0,4,6,2],[0,0,5,7,2]])
    normal,parts=comparison_objective(logits,targets,(4,5),'uniform')
    assert torch.allclose(normal,F.cross_entropy(logits.flatten(0,1),targets.flatten(),ignore_index=0))
    decision,_=comparison_objective(logits,targets,(4,5),'decision')
    assert decision.item()==pytest.approx(.8*parts['decision_ce']+.2*parts['continuation_ce'])
    paired,_=comparison_objective(logits,targets,(4,5),'paired')
    assert paired.item()==pytest.approx((decision.item()+.2*parts['pair_penalty'])/1.2)
    paired.backward()
    assert all(float(logits.grad[i,2].abs().sum())>0 for i in range(4))
    assert not logits.grad[:,:2].any()
    with pytest.raises(ValueError,match='quartet labels'):
        comparison_objective(logits,targets.flip(0),(4,5),'decision')


def test_pair_penalty_rewards_changed_neural_predictions():
    targets=torch.tensor([[0,4,2],[0,5,2],[0,4,2],[0,5,2]])
    constant=torch.zeros(4,3,8)
    good=constant.clone();good[[0,2],1,4]=3.;good[[1,3],1,5]=3.
    _,a=comparison_objective(constant,targets,(4,5),'paired')
    _,b=comparison_objective(good,targets,(4,5),'paired')
    assert b['pair_penalty']<a['pair_penalty']


def test_native_batch_decoding_matches_scalar(trained_language):
    from mentra.artifacts.language import load, restore_model
    _,tokenizer,run=trained_language;model=restore_model(load(run['checkpoint']))
    prompts=['A','A small bird','Question: 7 compared with 4\nAnswer: ','','The cat rests.']
    batched=sample_many(model,tokenizer,prompts,max_new_tokens=4,batch_size=3)
    scalar=[sample(model,tokenizer,p,max_new_tokens=4) for p in prompts]
    assert [r['token_ids'] for r in batched]==[r['token_ids'] for r in scalar]
    assert model.training


def test_offline_verifier_supports_all_six_skills():
    pairs=[('same_different','7 compared with 4','DIFFERENT'),
           ('matching','A = red, B = blue. What matches blue?','B'),
           ('position','What is last in 8, 3, 6?','6'),
           ('ordering','Arrange 3, 1, 2 from smallest to largest.','1, 2, 3'),
           ('quantity','How many ● in: ● ■ ●?','2'),
           ('relationships','A is larger than B. C is smaller than B. Which is largest?','A')]
    for stage,prompt,answer in pairs:assert solve(stage,prompt)==answer


def test_imported_dataset_hashes_and_contrastive_split_guards():
    # Portable tests use synthetic records, not a user's attachment or private weights.
    train=[]
    for i in range(80):
        for a,b,answer in [(f'a{i}',f'b{i}','DIFFERENT'),(f'a{i}',f'a{i}','SAME')]:
            train.append({'id':f't-{i}-{answer}','stage':'same_different','prompt':f'{a} compared with {b}','answer':answer})
    data={'train':train}
    for split,prefix in [('dev','d'),('test_length','e')]:
        data[split]=[{'id':f'{split}-{i}-{answer}','stage':'same_different',
                      'prompt':f'{prefix}{i} compared with {prefix if answer=="SAME" else "z"}{i}','answer':answer}
                     for answer in ['SAME','DIFFERENT'] for i in range(70)]
    # A supplied TRAIN negative cannot create a positive that belongs to DEV.
    data['dev'].append({'id':'reserved','stage':'same_different','prompt':'a0 compared with a0','answer':'SAME'})
    groups,evaluations,audit=build_comparisons(data)
    assert audit['rejected_source_groups']>=1
    assert all(all('a0' not in r['operands'] for r in g['items']) for g in groups)
    assert all(len(rows)==128 for rows in evaluations.values())
    assert item(('7','7'),'x','train','test')['answer']=='SAME'


def test_relational_neural_updates_and_exact_resume(trained_language,tmp_path):
    from mentra.artifacts.checkpoints import file_sha256
    from mentra.artifacts.language import load
    from mentra.training.language import LanguageOptions
    from mentra.training.relational import train_relational

    torch.set_num_threads(1)
    docs,tok,run=trained_language;origin=load(run['checkpoint'])
    parent={'path':run['checkpoint'],'sha256':file_sha256(run['checkpoint'])}
    options=LanguageOptions(experiment=True,model=origin['config'],sequence_length=128,total_steps=17,batch_size=4)
    groups=[{'id':'quad-test','items':[item(values,str(i),'train','unit test')
              for i,values in enumerate([('A','A'),('A','B'),('B','B'),('B','A')])]}]
    old=[d for d in docs if d['split']=='train']
    _,full=train_relational(origin,tok,groups,old,tmp_path/'full',options,parent,'paired')
    _,partial=train_relational(origin,tok,groups,old,tmp_path/'resume',options,parent,'paired',stop_after=5)
    assert not partial['complete']
    _,again=train_relational(origin,tok,groups,old,tmp_path/'resume',options,parent,'paired')
    assert full['weights_sha256']==again['weights_sha256']!=origin['weights_sha256']
    assert full['schedule_sha256']==again['schedule_sha256']
    assert full['labels']==again['labels']==1200
    assert full['replay_labels']==180 and full['replay_fraction']==.15
    assert again['seconds']>=partial['seconds']
    assert file_sha256(run['checkpoint'])==parent['sha256']
