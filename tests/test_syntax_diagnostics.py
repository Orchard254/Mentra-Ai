"""Post-selection syntax diagnostic integrity checks."""
from mentra.syntax_curriculum import make_examples, TRAIN_TEMPLATES
from mentra.syntax_diagnostics import validation_on_familiar_templates


def test_only_heldout_validation_terms_in_diagnostic():
    stages, _ = make_examples(train_pairs=8, eval_terms=5)
    transformed = validation_on_familiar_templates(stages)
    expected = {item[1] for skill in ('who', 'action') for item in stages['val'][skill]}
    assert len(transformed) == len(TRAIN_TEMPLATES)
    for _, questions in transformed:
        answers = {item[1] for skill in questions for item in questions[skill]}
        assert answers == expected
        assert not answers.intersection(item[1] for skill in ('who', 'action') for item in stages['test'][skill])
        assert not answers.intersection(item[1] for skill in ('who', 'action') for item in stages['train'][skill])


def test_familiar_template_diagnostic_is_well_formed():
    stages, _ = make_examples(train_pairs=8, eval_terms=5)
    results = validation_on_familiar_templates(stages)
    for _, questions in results:
        assert len(questions['who']) == 5
        assert len(questions['action']) == 5
        for skill in ('who', 'action'):
            assert all(item[0].endswith('Who? ' if skill == 'who' else 'Action? ')
                       for item in questions[skill])
