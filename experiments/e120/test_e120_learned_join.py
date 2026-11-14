"""Focused local regression checks, not a substitute for full repository CI."""
import hashlib,json,torch,numpy as np
from pathlib import Path
from e120_learned_join import (HERE,ROOT,SEEDS,TRAIN_PARENTS,DEV_PARENTS,TEST_PARENTS,
 TRAIN_ALIASES,HOLDOUT_IN_FAMILY,TEST_ALIASES,PARENTS,ALIASES,ALIAS_LIST,
 parents_for,LearnedJoin,make_batch,output_probabilities,score_batch,
 fingerprint,N_ROWS,ROW_PARENT,ROW_REL)
from e120_predict import predict


def test_word_identity_and_parent_groups_are_separated():
    assert not (set(TRAIN_PARENTS)&(set(DEV_PARENTS)|set(TEST_PARENTS)))
    assert not set(DEV_PARENTS)&set(TEST_PARENTS)
    assert not (set(TRAIN_ALIASES)&set(HOLDOUT_IN_FAMILY))
    assert not (set(TRAIN_ALIASES)&set(TEST_ALIASES))
    assert not (set(HOLDOUT_IN_FAMILY)&set(TEST_ALIASES))
    assert len(TEST_PARENTS)==3 and len(HOLDOUT_IN_FAMILY)==8


def test_old_neural_components_are_loaded_from_real_frozen_e119_checkpoints():
    for seed in SEEDS:
        src=parents_for(seed)
        assert sum(p.numel() for p in src['memory'].parameters())==22971
        assert sum(p.numel() for p in src['type'].parameters())==2509
        assert all(not p.requires_grad for m in (src['memory'],src['type']) for p in m.parameters())
        assert src['q'].shape==(28,48)
        assert src['values'].shape==(26,)
        assert src['memory'].eval() and src['type'].eval()
        for filename,expected in src['parent_files'].items():
            assert hashlib.sha256((ROOT/filename).read_bytes()).hexdigest()==expected


def test_new_model_actually_trains_and_can_backpropagate_without_old_weights():
    torch.set_num_threads(1)
    src=parents_for(1301)
    torch.manual_seed(120)
    head=LearnedJoin();initial=fingerprint(head)
    batch=make_batch(src,TRAIN_ALIASES,np.random.default_rng(2),batch_size=16,nrows=8)
    opt=torch.optim.Adam(head.parameters(),lr=.01)
    p,_=output_probabilities(head,batch['q'],batch['req'],batch['key'],batch['row_rel'],batch['value'])
    loss=-torch.log(p[torch.arange(16),batch['answer']].clamp_min(1e-9)).mean()
    opt.zero_grad();loss.backward()
    assert any(x.grad is not None for x in head.parameters())
    assert all(x.grad is None for m in (src['memory'],src['type']) for x in m.parameters())
    opt.step()
    assert fingerprint(head)!=initial


def test_real_saved_checkpoint_and_no_old_weight_change():
    for seed in SEEDS:
        ck=torch.load(HERE/'results'/f'seed_{seed}'/'learned_composer.pt',weights_only=True)
        h=LearnedJoin();h.load_state_dict(ck['state_dict'])
        assert fingerprint(h)==ck['fingerprint']
        assert all(ck['old_files'].values())
        src=parents_for(seed)
        assert ck['old_fingerprints']==src['parent_fingerprints']
        assert ck['old_files']==src['parent_files']
        assert h.net[0].in_features==196


def test_heldout_parent_relationship_composition_and_counterfactuals():
    d=json.loads((HERE/'results'/'summary.json').read_text())
    for group in ('heldout_parent_original','heldout_parent_rewired','heldout_alias_rewired'):
        r=d['aggregate'][group]
        assert r['total']>100
        assert r['correct']==r['total']
        assert r['row_correct']==r['row_total']
        assert r['symbolic']==r['total']
        assert r['nearest']<r['correct']


def test_ablations_show_model_depends_on_both_query_and_relation():
    b=json.loads((HERE/'results'/'ablations.json').read_text())['aggregate']['heldout_parent']
    assert b['normal']==b['examples']==b['symbolic']
    for key in ('untrained_neural','no_query','wrong_relation_request',
                'wrong_parent_keys','wrong_relation_labels','no_table_copy_prior'):
        assert b[key]<b['normal']//2,(key,b[key])


def test_predictions_follow_frozen_relationships_but_change_when_table_changes():
    for seed in SEEDS:
        assert predict('salmon','part',seed)['answer']=='fins'
        assert predict('salmon','action',seed)['answer']=='swims'
        assert predict('sparrow','part',seed)['answer']=='wings'
        assert predict('scalpel','part',seed)['answer']=='blade'
        altered=predict('salmon','part',seed,'fish','part','feathers')
        assert altered['answer']=='feathers'
        assert altered['selected_row']['parent']=='fish'
        assert altered['replacement_counterfactual'] is True


def test_unknown_alias_and_relation_safely_abstain():
    assert predict('otter')['reason']=='ALIAS_NOT_TAUGHT_TO_FROZEN_E119'
    assert predict('salmon','smell')['reason']=='RELATION_NOT_TAUGHT'


def test_batched_output_is_from_neural_logits_not_a_symbolic_join():
    src=parents_for(1301)
    ck=torch.load(HERE/'results'/'seed_1301'/'learned_composer.pt',weights_only=True)
    m=LearnedJoin();m.load_state_dict(ck['state_dict']);m.eval()
    b=make_batch(src,TEST_ALIASES,np.random.default_rng(26),batch_size=40,nrows=26)
    normal=score_batch(m,b)
    assert normal['correct']==40
    # Change only relational encoding, keeping target unchanged: learned answer changes.
    modified=dict(b,row_rel=1-b['row_rel'])
    assert score_batch(m,modified)['correct']<10


def test_all_old_e119_training_artifacts_remain_byte_identical():
    orig=json.loads((ROOT/'mentra_e119'/'results'/'seed_1301'/'report.json').read_text())
    ck=torch.load(ROOT/'mentra_e119'/'results'/'seed_1301'/'relationship_memory.pt',weights_only=True)
    assert orig['old_fingerprints_unchanged'] and orig['old_outputs_unchanged']
    assert ck['fingerprint']==orig['memory_fingerprint']
    assert not any('learned_composer' in k for k in ck['state_dict'])