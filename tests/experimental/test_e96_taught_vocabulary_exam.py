"""E96 target-aligned exam must use only taught words in new sentences."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'experiments'))
from structural_sentence_e96 import datasets
from e96_taught_vocabulary_exam import restrict_to_taught_vocabulary

def test_no_exam_word_is_outside_the_training_vocabulary():
    for seed in range(20261113,20261118):
        split=datasets(seed,'rotated')
        exam,protocol=restrict_to_taught_vocabulary(split,seed)
        taught={w for row in split['train'] for w in row['tokens']}
        assert len(exam)==60
        assert sum(row['label']==0 for row in exam)==30
        assert sum(row['label']==1 for row in exam)==30
        assert all(set(row['tokens'])<=taught for row in exam)
        assert {row['template'] for row in exam}.isdisjoint({row['template'] for row in split['train']})
        assert 3<=protocol['distinct_exam_templates']<=6
        assert protocol['previously_unseen_tokens_in_exam']==[]

def test_taught_words_can_have_different_roles_in_different_sentences():
    split=datasets(20261113,'rotated')
    exam,_=restrict_to_taught_vocabulary(split,20261113)
    assert all(row['target_stem'] in {t['target_stem'] for t in split['train']} for row in exam)
