"""E112 focused experiment tests; not complete repo CI or Academy examination."""
import copy, json, pathlib, sys, tempfile
import torch
import pytest
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent))
import e112_missing_letters as e
import e112_memory as mem


def test_prior_errors_are_the_basis_for_sampling():
    assert set(e.HARD_POS)=={'blanket','kettle','crystal','brother','feather','bridge','capture','combine','calculate','escape','monitor','compare'}
    assert set(e.HARD_REV)=={'exasperation','expensively'}
    assert len(e.HARD)==14


def test_new_test_words_previously_unseen_and_word_type_disjoint():
    x,meta=e.make_data(112031)
    assert len(x['new_train'])==900 and len(x['new_dev'])==126 and len(x['new_test'])==270
    assert len(x['new_nonce'])==270
    assert not (set(x['new_train'])&set(x['new_dev']) or set(x['new_test'])&set(x['new_train']) or set(x['new_test'])&set(x['new_dev']))
    assert not set(x['new_test'])&e.all_prior_word_forms()
    assert not set(x['new_nonce'])&e.all_prior_word_forms()


def test_one_two_and_three_holes_have_exact_positions():
    rng=e.random.Random(48)
    for n in [1,2,3]:
        word='exasperation'
        masked=e.mask_word(word,n,rng,contiguous=n%2==0)
        assert len(masked)==len(word) and masked.count('_')==n
        assert all(a==b or a=='_' for a,b in zip(masked,word))


def test_inputs_reject_invalid_characters():
    for s in ['','a_a','word?','a'*13,'abc abc']:
        with pytest.raises(ValueError):e.tokenize_masked([s])
    assert e.tokenize_masked(['p_ncil']).shape==(1,12)


def test_all_original_weights_are_actually_frozen():
    modules,hashes,files,known=e.load_parents(1301)
    assert len(modules)==6 and len(files)==6
    assert all(not p.requires_grad for m in modules for p in m.parameters())
    assert {k:e.fingerprint(m) for k,m in zip(('source','recognizer','pos','reverse','router','cloze'),modules)}==hashes


def test_stored_character_head_remains_fixed_and_reload_matches():
    source,head=e.load_head(1301)
    prior=e.fingerprint(source)
    trial=['p_ncil','bl_nket','calcu_ate']
    expected=e.reconstruct(head,source,trial)
    again=e.reconstruct(head,source,trial)
    assert expected==again
    assert e.fingerprint(source)==prior
    assert not any(p.requires_grad for p in head.parameters())


def test_saved_memory_model_corrects_previous_hard_word_masks():
    source,head,bank=mem.load_memory(1301)
    data,_=e.make_data()
    reserved=e.reserved_patterns(data,112031)
    samples=[reserved[w][1] for w in data['hard']]
    out,confidence=mem.predict(head,source,samples,bank)
    assert out==data['hard']
    assert len(confidence)==len(data['hard'])
    assert not any(p.requires_grad for p in head.parameters())


def test_familiar_dictionary_comparator_is_separate_not_in_neural_inference():
    assert mem.unambiguous_matching('p_ncil',['pencil','cancel'])=='pencil'
    assert mem.unambiguous_matching('c_t',['cat','cot'])=='<AMBIGUOUS_OR_UNKNOWN>'
    assert mem.unambiguous_matching('z_o',['cat','cot'])=='<AMBIGUOUS_OR_UNKNOWN>'


def test_checkpoint_head_hash_rejects_tampering():
    seed=1301
    orig=e.HERE/'results'/f'seed_{seed}'/'masked_letter_head.pt'
    with tempfile.TemporaryDirectory() as tmp:
        p=pathlib.Path(tmp)/f'seed_{seed}';p.mkdir()
        data=torch.load(orig,weights_only=True,map_location='cpu')
        key=next(iter(data['state_dict']))
        data['state_dict'][key]=data['state_dict'][key].clone()
        data['state_dict'][key].flatten()[0]+=0.1
        torch.save(data,p/'masked_letter_head.pt')
        with pytest.raises(ValueError,match='Tampered'):
            e.load_head(seed,tmp)


def test_retention_and_learning_reports_are_grounded():
    for seed in [1301,1302,1303]:
        p=e.HERE/'results'/f'seed_{seed}'
        a=json.loads((p/'report.json').read_text())
        b=json.loads((p/'memory_report.json').read_text())
        assert a['parents_frozen_and_retained'] is True and b['old_outputs_unchanged'] is True
        assert a['params_frozen']==118573
        assert a['eval']['new_word_types']['total']==810
        assert b['familiar_reserved']['total']==342
        assert b['hardword_reserved']['total']==42
        assert e.fingerprint(e.load_head(seed)[1])==a['head_hash']
        assert e.fingerprint(mem.load_memory(seed)[1])==b['model_hash']


def test_saved_inference_routes_to_familiar_or_novel_without_changing_parents():
    from e112_predict import predict_masked
    a=predict_masked(['bl_nket','p_ncil'],seed=1301,mode='auto')
    assert [x['output'] for x in a]==['blanket','pencil']
    assert all(x['model']=='familiar_closed_bank' for x in a)
    b=predict_masked(['zzzzzz___'],seed=1301,mode='novel')
    assert len(b[0]['output'])==9 and b[0]['output'].startswith('zzzzzz')


def test_random_embedding_control_and_summary_safeguards():
    s=json.loads((e.HERE/'summary.json').read_text())
    assert s['frozen_params']==118573
    assert s['new_trainable_parameters']=={'character':27306,'memory':30466}
    assert s['comparison']['memory_familiar_reserved']['correct']==974
    assert s['comparison']['character_new_word_types']['correct']==208
    assert s['comparison']['random_frozen_chars_new_word_types']['correct']==200
    assert s['same_word_types_reused_across_seeds'] is True