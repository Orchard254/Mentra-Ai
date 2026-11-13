"""E96 audit gate tests; real-result audit run separately via CLI."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'experiments'))
from e96_taught_skills_gate import audit, SKILLS

def test_each_audited_skill_was_explicitly_taught():
    assert set(SKILLS)=={'target_noun_or_verb','every_token_pos','subject_action_object_roles','sentence_pattern'}
    assert all(condition in {'target_only','all_word_tags','full_breakdown'} for condition,_ in SKILLS.values())

def test_failure_blocks_freezing_even_if_mean_is_high():
    def data(train,test):
        return {'train': {k:train for k in ['target_accuracy','token_pos_accuracy','semantic_role_accuracy','sentence_frame_accuracy']},
                'test': {k:test for k in ['target_accuracy','token_pos_accuracy','semantic_role_accuracy','sentence_frame_accuracy']}}
    rows=[{'seed':1,'train_sentences':480,'test_sentences':240,
           'results':{k:data(1,1) for k in ['target_only','all_word_tags','full_breakdown']}},
          {'seed':2,'train_sentences':480,'test_sentences':240,
           'results':{k:data(1,.90) for k in ['target_only','all_word_tags','full_breakdown']}}]
    report=audit({'results':rows})
    assert not any(v['promote_to_frozen'] for v in report['skills'].values())
    assert all(v['train_seeds_passed']==2 for v in report['skills'].values())
    assert all(v['new_sentence_seeds_passed']==1 for v in report['skills'].values())
    assert report['no_training_performed_by_audit']
