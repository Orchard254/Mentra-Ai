"""Unit gate: corpus identity and exact-line contamination."""
from pathlib import Path
import pytest
from mentra.data.corpus import load_corpus


def test_detect_cross_split_exact_text_leakage(tmp_path: Path):
    train = tmp_path / "train.txt"
    val = tmp_path / "val.txt"
    train.write_text("a long shared line of learning.\nUnique training material.\n", encoding="utf-8")
    val.write_text("a long shared line of learning.\nIndependent validation content.\n", encoding="utf-8")
    with pytest.raises(ValueError, match="leakage"):
        load_corpus(train, val, 8)
from mentra.data.corpus import load_exercises, reject_exercise_overlap


def test_k0_exercise_files_have_verified_public_splits():
    root = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "legacy" / "academy" / "k0"
    train = load_exercises(root / "teaching_examples.jsonl", lesson_id="K0", split="train")
    diagnostic = load_exercises(root / "diagnostic_examples.jsonl", lesson_id="K0", split="diagnostic")
    val = load_exercises(root / "validation_examples.jsonl", lesson_id="K0", split="validation")
    assert (len(train), len(diagnostic), len(val)) == (255, 120, 120)
    assert len({x.id for x in train + diagnostic + val}) == 495
    assert len({x.prompt for x in train + diagnostic + val}) == 495
    assert len({x.skill_family for x in train}) == 6
    reject_exercise_overlap(train, val)
    reject_exercise_overlap(train, diagnostic)


def test_academy_loader_rejects_tampered_split_and_duplicate(tmp_path: Path):
    import json

    record = dict(id="K0-1", lesson_id="K0", skill_family="case_conversion",
                  split="train", phase="worked", prompt="Make B lowercase.",
                  expected_answer="b", teaching_hint="Same letter.", source="project_generated_original")
    path = tmp_path / "exercises.jsonl"
    path.write_text(json.dumps(record) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="wrong lesson or split"):
        load_exercises(path, lesson_id="K0", split="validation")
    path.write_text((json.dumps(record) + "\n") * 2, encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        load_exercises(path, lesson_id="K0", split="train")
    path.write_text(json.dumps({**record, "expected_answer": "B\nb"}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="multiline"):
        load_exercises(path, lesson_id="K0", split="train")


def test_reject_identical_question_across_splits(tmp_path: Path):
    import json

    record = dict(id="K0-1", lesson_id="K0", skill_family="case_conversion",
                  split="train", phase="worked", prompt="Make B lowercase.",
                  expected_answer="b", teaching_hint=None, source="project_generated_original")
    a, b = tmp_path / "train.jsonl", tmp_path / "val.jsonl"
    a.write_text(json.dumps(record) + "\n", encoding="utf-8")
    b.write_text(json.dumps({**record, "id": "K0-2", "split": "validation", "phase": "validation"}) + "\n",
                 encoding="utf-8")
    train = load_exercises(a, lesson_id="K0", split="train")
    val = load_exercises(b, lesson_id="K0", split="validation")
    with pytest.raises(ValueError, match="leakage"):        reject_exercise_overlap(train, val)
def test_uppercase_and_lowercase_exercises_must_remain_distinct(tmp_path: Path):
    import json

    first = dict(id="K0-A", lesson_id="K0", skill_family="case_identification",
                 split="train", phase="independent_practice",
                 prompt="Is letter A uppercase or lowercase?", expected_answer="uppercase",
                 teaching_hint=None, source="project_generated_original")
    second = {**first, "id": "K0-a",
              "prompt": "Is letter a uppercase or lowercase?",
              "expected_answer": "lowercase"}
    path = tmp_path / "cases.jsonl"
    path.write_text(json.dumps(first) + "\n" + json.dumps(second) + "\n", encoding="utf-8")
    records = load_exercises(path, lesson_id="K0", split="train")
    assert len(records) == 2
    assert {x.expected_answer for x in records} == {"uppercase", "lowercase"}


def test_foundation_splits_have_disjoint_comparison_operands_and_verified_labels():
    from mentra.data.foundations import make_lessons, validate_lessons
    lessons = make_lessons()
    validate_lessons(lessons)
    assert lessons == make_lessons()
    same = lessons[-1]
    operands = []
    for split in (same.train, same.validation, same.exam):
        operands.append({x for row in split for x in row.prompt[:-1].split()[1:]})
        assert sum(row.answer == '1' for row in split) == len(split) // 2
        for row in split:
            a, b = row.prompt[:-1].split()[1:]
            assert row.answer == ('1' if list(a) == list(b) else '0')
    assert not operands[0] & operands[1]
    assert not operands[0] & operands[2]
    assert not operands[1] & operands[2]


def test_comparison_repair_is_stratified_and_disjoint():
    from mentra.data.foundations import make_comparison_repair
    lesson = make_comparison_repair()
    operand_sets=[]
    for split in (lesson.train,lesson.validation,lesson.exam):
        counts={};operands=set()
        for r in split:
            a,b=r.prompt[:-1].split()[1:];operands.update((a,b))
            assert len(a)==len(b)==3
            changed=tuple(i for i in range(3) if a[i]!=b[i])
            counts[changed]=counts.get(changed,0)+1
            assert r.answer==str(int(not changed))
        assert counts[()]==len(split)//2
        for changed in ((0,),(1,),(2,),(0,1,2)):
            assert counts[changed]==len(split)//8
        operand_sets.append(operands)
    assert not operand_sets[0]&operand_sets[1]
    assert not operand_sets[0]&operand_sets[2]
    assert not operand_sets[1]&operand_sets[2]


def test_scaffolds_exclude_history_and_preserve_position_labels(tmp_path):
    import json
    from mentra.data.foundations import prepare_scaffolds
    path=tmp_path/'history.jsonl'
    path.write_text(json.dumps({'prompt':'SAME ABC DEF=','answer':'0'})+'\n')
    datasets, audit=prepare_scaffolds([path])
    pools=[set(audit['pools'][x]) for x in ('train','validation','confirmation')]
    assert all(not pool & {'ABC','DEF'} for pool in pools)
    assert not pools[0]&pools[1] and not pools[0]&pools[2] and not pools[1]&pools[2]
    for name,records in datasets.items():
        for r in records:
            op,*parts=r.prompt[:-1].split()
            if op.startswith('POS'):
                i=int(op[-1])-1
                expected='1' if list(parts[0])[i]==list(parts[1])[i] else '0'
            elif op=='ALL':
                expected='0' if '0' in parts else '1'
            else:
                expected='0' if parts[0]!=parts[1] else '1'
            assert r.answer==expected
        if '/reproduction' not in name:
            assert sum(r.answer=='1' for r in records)==len(records)//2
    assert len(datasets['symbol/reproduction'])==256
    assert len(datasets['combine/reproduction'])==8
    with pytest.raises(ValueError,match='historical'):
        prepare_scaffolds([])
    with pytest.raises(FileNotFoundError):
        prepare_scaffolds([tmp_path/'missing'])


def test_fresh_hard_negative_examples_exclude_reserved_and_historical_operands():
    import itertools
    from collections import Counter
    from mentra.data.foundations import fresh_comparison_rows,ALPHABET
    excluded={''.join(x) for x in list(itertools.product(ALPHABET,repeat=3))[:3500]}
    splits,audit=fresh_comparison_rows(excluded)
    assert not set(audit['pools']['train'])&set(audit['pools']['validation'])
    for split,records in splits.items():
        counts=Counter()
        for row in records:
            a,b=row.prompt[:-1].split()[1:]
            assert a not in excluded and b not in excluded
            changes=tuple(i for i in range(3) if a[i]!=b[i])
            assert row.answer==str(int(a==b))
            counts[changes]+=1
        assert counts[()]==len(records)//2
        for category in ((0,),(1,),(2,),(0,1,2)):
            assert counts[category]==len(records)//8
    with pytest.raises(ValueError,match='insufficient'):
        fresh_comparison_rows({''.join(x) for x in itertools.product(ALPHABET,repeat=3)})


def test_position_contrasts_defeat_whole_string_equality_shortcut():
    from mentra.data.foundations import fresh_comparison_rows,positional_contrasts
    splits,_=fresh_comparison_rows(set())
    for records in splits.values():
        for position in range(3):
            contrast=positional_contrasts(records,position)
            assert sum(r.answer=='1' for r in contrast)==len(contrast)//2
            shortcut_correct=0;off_position_positive=0
            for r in contrast:
                a,b=r.prompt[:-1].split()[1:]
                assert r.answer==str(int(a[position]==b[position]))
                shortcut_correct+=str(int(a==b))==r.answer
                off_position_positive+=r.answer=='1' and a!=b
            assert shortcut_correct/len(contrast)==.75
            assert off_position_positive==len(contrast)//4


def test_routing_rows_pair_the_two_operations_that_disagree():
    from mentra.data.foundations import Row,routing_rows
    same=(Row('SAME ABC ABD=','0'),Row('SAME ABC ABC=','1'))
    position=(Row('POS1 ABC ABD=','1'),Row('POS2 ABC ABD=','1'),Row('POS3 ABC ABD=','0'))
    rows,groups=routing_rows(same,position)
    # POS3 agrees with SAME on this pair, so only two groups conflict.
    assert len(groups)==2
    assert all(len(group)==2 for group in groups)
    assert all({row.answer for row in group}=={'0','1'} for group in groups)
    for group in groups:
        same_row=[row for row in group if row.prompt.startswith('SAME ')][0]
        pos_row=[row for row in group if not row.prompt.startswith('SAME ')][0]
        left,right=same_row.prompt[:-1].split()[1:]
        assert same_row.answer=='0' and pos_row.answer=='1'
        assert left==pos_row.prompt[:-1].split()[1]
    assert rows==tuple(sorted(rows,key=lambda row:row.prompt))
    assert {row.prompt for row in rows}=={row.prompt for group in groups for row in group}
    with pytest.raises(ValueError,match='no conflicting'):
        routing_rows((Row('SAME ABC ABC=','1'),),(Row('POS1 ABC ABC=','1'),))
    with pytest.raises(ValueError,match='duplicate operand'):
        routing_rows((Row('SAME ABC ABD=','0'),Row('SAME ABC ABD=','1')),())


def test_readiness_oracle_is_deterministic_and_rejects_unknown_operands():
    from mentra.data.readiness import readiness_oracle,readiness_prompt
    assert readiness_oracle('NEXT A=')=='B'
    assert readiness_oracle('NEXT AB=')=='BC'
    assert readiness_oracle('NEXT P=')=='A'
    assert readiness_oracle('NEXT PA=')=='AB'
    assert readiness_prompt('AB')=='NEXT AB='
    with pytest.raises(ValueError,match='operand length'):
        readiness_oracle('NEXT ABC=')
    with pytest.raises(ValueError,match='unknown readiness symbol'):
        readiness_oracle('NEXT Z=')
    with pytest.raises(ValueError,match='invalid readiness prompt'):
        readiness_oracle('NEXT AB')


def test_readiness_lesson_splits_are_disjoint_verified_and_cover_every_symbol():
    from mentra.data.readiness import ALPHABET,make_readiness_lesson,readiness_oracle,validate_readiness_lesson
    lesson=make_readiness_lesson()
    audit=validate_readiness_lesson(lesson)
    prompts=[{row.prompt for row in split} for split in (lesson.train,lesson.validation,lesson.exam)]
    assert not prompts[0]&prompts[1] and not prompts[0]&prompts[2] and not prompts[1]&prompts[2]
    for split in (lesson.train,lesson.validation,lesson.exam):
        assert all(readiness_oracle(row.prompt)==row.answer for row in split)
    words=[row.prompt[len('NEXT '):-1] for row in lesson.train]
    for position in (0,1):
        assert set(ALPHABET)<={word[position] for word in words if len(word)>position}
    assert audit['symbols_per_position']=={'0':16,'1':16}
    assert (audit['train'],audit['validation'],audit['exam'])==(80,32,64)


def test_readiness_lesson_is_deterministic_and_rejects_split_leakage():
    from mentra.data.foundations import Lesson,digest
    from mentra.data.readiness import make_readiness_lesson,validate_readiness_lesson
    first=make_readiness_lesson()
    second=make_readiness_lesson(seed=1701)
    assert digest(first.train)==digest(second.train)
    assert [row.prompt for row in first.exam]==[row.prompt for row in second.exam]
    assert digest(first.exam)!=digest(make_readiness_lesson(seed=99).exam)
    leaked=Lesson(first.name,first.train,first.train,first.exam,'leaked')
    with pytest.raises(ValueError,match='overlap'):
        validate_readiness_lesson(leaked)
    from mentra.data.foundations import Row
    broken=(Row(first.exam[0].prompt,'Z'),)+first.exam[1:]
    mislabelled=Lesson(first.name,first.train,first.validation,broken,'wrong')
    with pytest.raises(ValueError,match='answer key'):
        validate_readiness_lesson(mislabelled)
