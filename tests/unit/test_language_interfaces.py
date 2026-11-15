import json

from mentra.interfaces.cli import main, parser


def test_v2_cli_generation_and_legacy_doctor(trained_language, capsys):
    _, _, report = trained_language
    assert main(['v2', 'generate', '--checkpoint', report['checkpoint'], '--prompt', 'A', '--max-new-tokens', '2']) == 0
    result = json.loads(capsys.readouterr().out)
    assert result['source'] == 'unedited native V2 model output'
    assert parser().parse_args(['doctor']).cmd == 'doctor'
