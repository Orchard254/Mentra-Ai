import json

from mentra.interfaces.cli import main, parser


def test_v2_cli_generation_and_single_surface_probe(trained_language, capsys):
    _, _, report = trained_language
    assert main(['v2', 'generate', '--checkpoint', report['checkpoint'], '--prompt', 'A', '--max-new-tokens', '2']) == 0
    result = json.loads(capsys.readouterr().out)
    assert result['source'] == 'unedited native V2 model output'
    assert parser().parse_args(['v2', 'probe']).operation == 'probe'


def test_cli_development_evaluation(trained_language, capsys):
    from pathlib import Path
    _docs, _, report = trained_language
    corpus = Path(__file__).resolve().parents[1] / 'fixtures/authored.jsonl'
    assert main(['v2', 'evaluate', '--checkpoint', report['checkpoint'], '--corpus', str(corpus),
                 '--stage', 'letters', '--prompt', 'A', '--max-new-tokens', '2']) == 0
    result = json.loads(capsys.readouterr().out)
    assert result['verdict'].startswith('observations_only')


def test_continue_inherits_accepted_policy_and_checks_frozen_tokenizer(monkeypatch, tmp_path):
    from mentra.curriculum import planner
    from mentra.interfaces import language as interface
    from mentra.interfaces.cli import parser
    from mentra.tokenization.bpe import ByteBPE
    from mentra.training import continuation

    parent_policy = {"max_loss_increase": 0.4, "min_new_improvement": 0.02}
    parent = {
        "checkpoint": str(tmp_path / "accepted.pt"),
        "profile": "foundation",
        "policy": parent_policy,
    }
    records = [{
        "id": "new-sentence-source",
        "split": "train",
        "stage": "sentences",
        "text": "A new lesson sentence.",
    }]
    captured = {}

    monkeypatch.setattr(planner, "accepted", lambda _ledger: parent)
    monkeypatch.setattr(interface, "load", lambda _path: {"sources": {"receipts": []}})
    monkeypatch.setattr(interface, "load_documents", lambda _path: records)
    monkeypatch.setattr(ByteBPE, "load", classmethod(lambda _cls, _path: object()))

    def fake_continue(_records, _tokenizer, _output, options, _ledger, *, policy=None, qualification=None):
        captured["options"] = options
        captured["policy"] = policy
        captured["qualification"] = qualification
        return {"status": "captured"}

    monkeypatch.setattr(continuation, "continue_lesson", fake_continue)
    args = parser().parse_args([
        "v2", "continue",
        "--corpus", str(tmp_path / "corpus.jsonl"),
        "--tokenizer", str(tmp_path / "tokenizer.json"),
        "--output", str(tmp_path / "candidate"),
        "--ledger", str(tmp_path / "ledger"),
        "--lesson-id", "V2/sentences-001",
        "--stage", "sentences",
        "--steps", "8",
        "--eval-every", "1",
    ])
    assert interface.execute(args) == {"status": "captured"}
    assert captured["policy"].max_loss_increase == 0.4
    assert captured["policy"].min_new_improvement == 0.02
    assert captured["options"].profile == "student"
    assert captured["options"].allow_new_sources_with_frozen_tokenizer is True
    assert captured["qualification"] is None
