import json
from collections import Counter
from pathlib import Path

from mentra.data.blanks import audit_separation, teaching_documents
from mentra.tokenization.bpe import digest
from mentra.training.blanks import load_rows

ROOT = Path(__file__).resolve().parents[2] / 'research/blank-prerequisite/protocol'


def test_blank_bank_is_verified_and_heldout_categories_are_complete():
    rows = load_rows(ROOT/'teaching.jsonl','train'); exam = load_rows(ROOT/'examination.jsonl','examination')
    assert len(rows)==146 and sum(r['approved_for_neural_training'] for r in rows)==140
    assert len(exam)==112
    assert Counter(r['level'] for r in rows)=={'B0':32,'B1':36,'B2':72,'D0':3,'D1':3}
    core=[r for r in exam if r['level']=='B2']
    cells=Counter((r['position'],r['mode'],r['replacement_words']) for r in core)
    assert len(cells)==12 and set(cells.values())=={8}
    assert audit_separation(rows,exam)['full_prompt_answer_family_frame_replacement_overlap']==0


def test_observed_train_parent_and_frozen_feedback_match_preregistration():
    plan=json.loads((ROOT/'plan.json').read_text());obs=json.loads((ROOT/'train-parent-observations.json').read_text())
    rows=load_rows(ROOT/'teaching.jsonl','train');exam=load_rows(ROOT/'examination.jsonl','examination')
    assert digest(rows)==plan['teaching_sha256'] and digest(exam)==plan['examination_sha256']
    assert digest(obs)==plan['observations_sha256']
    assert obs['weights_sha256']==plan['weights_sha256']
    assert all(r['output']['continuation']=='' and r['output']['token_ids']==[2] for r in obs['results']['items'])
    observed={r['id']:r['output'] for r in obs['results']['items']}
    for arm in ['demonstrations','mistake-explanations']:
        documents=teaching_documents(rows,observed if arm=='mistake-explanations' else None)
        assert digest(documents)==plan['arm_documents_sha256'][arm]
        published=[json.loads(s) for s in (ROOT/(arm+'-documents.jsonl')).read_text().splitlines()]
        assert documents==published and all(d['lesson_level'] in ['B0','B1','B2'] for d in documents)
