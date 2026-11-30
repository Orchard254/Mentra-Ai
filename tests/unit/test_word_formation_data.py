"""Focused gates for the productive word-formation dataset."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))

import word_formation_data as wf
from src.mentra.data.documents import load_documents


def test_root_sets_are_fixed_and_disjoint():
    sets = [set(wf.TRAIN_ROOTS), set(wf.DEV_ROOTS), set(wf.HELDOUT_ROOTS),
            set(wf.INVENTED_ROOTS), set(wf.LIMIT_TRAIN_ROOTS), set(wf.LIMIT_HELDOUT_ROOTS)]
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            assert sets[i].isdisjoint(sets[j])
    assert wf.HELDOUT_ROOTS == ('build', 'explore', 'design')


def test_english_rules_and_meanings():
    assert wf.derived('explore') == 'explorer'
    assert wf.derived('design') == 'designer'
    assert wf.derived('teach') == 'teacher'
    assert wf.verb('teach') == 'teaches'
    assert wf.verb('watch') == 'watches'
    assert wf.verb('farm') == 'farms'
    assert 'help someone learn' == wf.MEANINGS['teach']
    for roots in (wf.TRAIN_ROOTS, wf.DEV_ROOTS, wf.HELDOUT_ROOTS, wf.INVENTED_ROOTS):
        for root in roots:
            assert root in wf.MEANINGS and wf.MEANINGS[root] != root
    for root in wf.LIMIT_TRAIN_ROOTS + wf.LIMIT_HELDOUT_ROOTS:
        assert wf.derived(root) == root


def test_no_tautologies_or_irregular_agent_nouns():
    for rows in wf.build_all().values():
        for row in rows:
            body = row['text'].splitlines()[0].casefold()
            assert 'means to teach.' not in body or 'help' in body
            assert 'teachs' not in body
            assert 'sailer' not in body and 'cooker' not in body


def test_answers_and_family_isolation():
    for split, rows in wf.build_all().items():
        groups = {}
        for row in rows:
            for field in ('family', 'template_family'):
                key = (field, row[field])
                if key in groups:
                    assert groups[key] == split
                else:
                    groups[key] = split
            lines = row['text'].splitlines()
            body, answer = '\n'.join(lines[:-1]), lines[-1]
            assert answer.endswith('.')
            if row['component'] != 'generation':
                assert answer in {'yes.', 'no.'}
            if answer == 'no.' and row['component'] not in ('limits',):
                assert 'not ' in body.casefold() or 'cannot' in body.casefold()


def test_every_sentence_starts_with_a_capital():
    for rows in wf.build_all().values():
        for row in rows:
            for line in row['text'].splitlines()[:-1]:  # final line is the answer
                stripped = line.strip()
                if stripped and stripped[0].isalpha():
                    assert stripped[0].isupper(), row['text']


def test_committed_data_matches_generator():
    for name in ('train', 'development', 'sealed'):
        path = ROOT / 'datasets/curricula/word_formation' / f'{name}.jsonl'
        committed = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()
                     if line.strip()]
        generated = wf.build_all()[name]
        assert committed == generated, f'{name} JSONL is stale relative to generator'


def test_every_generated_sentence_has_natural_meaning_form():
    banned = ('planing', 'action of help ', 'work of help ', 'action of to ',
              'growing crops or raise', 'looking at something for time',
              'sitting on and being carried', 'doing effort to make',
              'looking at words and understand')
    scanned = 0
    for rows in wf.build_all().values():
        for row in rows:
            body = row['text'].casefold()
            scanned += 1
            for phrase in banned:
                assert phrase not in body, f'{phrase} in {row["text"]}'
    assert scanned > 1500


def test_all_meaning_phrases_are_explicit_and_checked():
    all_roots = (wf.TRAIN_ROOTS + wf.DEV_ROOTS + wf.HELDOUT_ROOTS + wf.INVENTED_ROOTS +
                 wf.LIMIT_TRAIN_ROOTS + wf.LIMIT_HELDOUT_ROOTS)
    for root in all_roots:
        assert root in wf.MEANINGS and wf.MEANINGS[root] != root
        assert root in wf.ING and wf.ING[root]
        assert not wf.ING[root].startswith(('planing', 'growing crops or raise'))
        assert ' or ' not in wf.ING[root] or ' or ' in wf.MEANINGS[root]
    assert wf.gerund('design') == 'planning how something will look or work'
    assert wf.gerund('farm') == 'growing crops or raising animals'


def test_generation_prompts_never_contain_the_answer():
    for rows in wf.build_all().values():
        for row in rows:
            if row['component'] != 'generation':
                continue
            lines = row['text'].splitlines()
            body, answer = '\n'.join(lines[:-1]), lines[-1]
            target = answer.rstrip('.')
            assert target.casefold() not in body.casefold(), row['text']
            assert ': -er' in body or '-er' in body


def test_generation_splits_match_plan():
    rows = wf.build_all()
    real_sealed = [r for r in rows['sealed'] if r['component'] == 'generation'
                   and not r['family_id'].split(':', 1)[1] in wf.INVENTED_ROOTS]
    invented_sealed = [r for r in rows['sealed'] if r['component'] == 'generation'
                       and r['family_id'].split(':', 1)[1] in wf.INVENTED_ROOTS]
    assert not real_sealed
    assert invented_sealed
    assert any(r['component'] == 'generation' for r in rows['train'])
    assert any(r['component'] == 'generation' for r in rows['development'])


def test_direct_generation_rows_exist():
    for split in ('train', 'development', 'sealed'):
        rows = [row for row in wf.build_all()[split] if row['component'] == 'generation']
        assert rows
        for row in rows:
            root = row['family_id'].split(':', 1)[1]
            answer = row['text'].splitlines()[-1].rstrip('.')
            assert answer == wf.derived(root)


def test_generated_files_load_and_are_balanced(tmp_path, monkeypatch):
    monkeypatch.setattr(wf, 'OUT', tmp_path)
    counts = wf.write()
    total, seen = 0, set()
    for name in ('train', 'development', 'sealed'):
        rows = load_documents(tmp_path / f'{name}.jsonl')
        assert rows and len(rows) == counts[name]
        total += len(rows)
        for row in rows:
            assert row['license'] == 'owner-authorized' and row['approved'] is True
            key = ' '.join(row['text'].casefold().split())
            assert key not in seen
            seen.add(key)
    assert total == sum(counts.values())


def test_emission_audit_reports_real_token_observations():
    import word_formation_audit as audit
    result = audit.audit()
    assert result['train_answer_ids'] > 0
    assert result['words']['explorer']['ids']
    assert isinstance(result['words']['explorer']['all_seen'], bool)
