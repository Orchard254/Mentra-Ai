from mentra.artifacts.language import load, restore_model
from mentra.data.documents import select, windows
from mentra.evaluation.language import next_token_metrics


def test_weighted_heldout_loss_has_source_receipt(trained_language):
    docs, tokenizer, report = trained_language
    state = load(report['checkpoint'])
    model = restore_model(state)
    data = windows(select(docs, 'development', ('letters',)), tokenizer, 16, split='development')
    result = next_token_metrics(model, data)
    assert result['tokens'] > 0 and result['loss'] > 0 and result['perplexity'] >= 1
    assert result['source_sha256'] == state['sources']['development']


def test_surface_metrics_do_not_replace_grammar_review():
    from mentra.evaluation.language import surface_metrics
    metrics = surface_metrics('cat cat cat. A chair')
    assert metrics['word_repetition'] > 0
    assert metrics['complete_sentence_rate'] == .5
    assert 'not syntax or grammar' in metrics['sentence_rate_scope']


def test_stage_guard_and_unedited_report(trained_language):
    import pytest

    from mentra.evaluation.language import assess
    docs, _, report = trained_language
    result = assess(report['checkpoint'], docs, stage='letters', prompts=['A'], max_new_tokens=4)
    assert result['samples'][0]['human_review']['grammar'] is None
    assert result['samples'][0]['source'] == 'unedited native V2 model output'
    assert result['heldout']['letters']['tokens'] > 0
    with pytest.raises(ValueError, match='exceeds recorded teaching'):
        assess(report['checkpoint'], docs, stage='paragraphs', prompts=['My garden'])
