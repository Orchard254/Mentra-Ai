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
