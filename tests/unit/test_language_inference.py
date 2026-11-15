from mentra.inference.language import generate


def test_standalone_deterministic_model_only_generation(trained_language):
    _, _, report = trained_language
    a = generate(report['checkpoint'], 'A', max_new_tokens=8)
    b = generate(report['checkpoint'], 'A', max_new_tokens=8)
    assert a == b
    assert a['source'] == 'unedited native V2 model output'
    assert a['profile'] == 'smoke'
    assert all(t not in (0, 1, 3) for t in a['token_ids'])
