"""Focused gates for the character pilot lesson script."""
import sys
import types
import torch
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

import character_pilot_lesson as cpl


def test_no_promotion_or_ledger_write():
    source = Path(cpl.__file__).read_text()
    for forbidden in ('record_decision', 'accepted(', 'ledger_lock', 'promote'):
        assert forbidden not in source, f'forbidden token: {forbidden}'


def test_uses_byte_level_wrapper():
    source = Path(cpl.__file__).read_text()
    assert 'ByteLevelTokenizer' in source
    assert 'sample_bytes' in source


def test_supports_control_arm():
    source = Path(cpl.__file__).read_text()
    assert '--control' in source
    assert 'character_pilot_control' in source


def test_accepted_weights_frozen():
    # accepted V2 baseline is cd29634 (committed + runtime + AGENTS); was stale c91a3c2d
    assert cpl.ACCEPTED_WEIGHTS == 'cd29634deec72170f6db75fe38b487920afd3811fb8111b148bd8b46a94380b4'


def test_answer_masked():
    source = Path(cpl.__file__).read_text()
    assert 'answer_masked=True' in source


def test_space_not_stripped_in_evaluator():
    """The evaluator must not strip spaces, or space generation cannot be scored."""
    source = Path(cpl.__file__).read_text()
    assert "expected = lines[-1]" in source, "expected must preserve spaces"
    assert "expected = lines[-1].strip()" not in source, "strip() on expected removes spaces"


def test_exact_match_preserves_space_behaviorally():
    """Behavioral test: exact_match must score leading-space answers correctly."""
    class FakeTokenizer:
        @property
        def sha256(self):
            return 'a' * 64
        @property
        def vocab_size(self):
            return 4096
        def encode(self, text, boundaries=False):
            return [ord(c) + 4 for c in text]
        def decode(self, ids, errors='replace'):
            return ''.join(chr(i - 4) for i in ids if i >= 4)

    class FakeModel:
        def __init__(self):
            self.training = True
            self.call_count = 0
            self.cfg = types.SimpleNamespace(context_size=64)

        def eval(self):
            self.training = False

        def train(self, mode):
            self.training = mode

        def __call__(self, tokens, targets=None):
            logits = torch.zeros(1, tokens.shape[1], 4096)
            self.call_count += 1
            if self.call_count == 1:
                logits[0, -1, 36] = 10.0  # space
            elif self.call_count == 2:
                logits[0, -1, 50] = 10.0  # period
            else:
                logits[0, -1, 2] = 10.0   # EOS
            return (logits, None)

    model = FakeModel()
    tok = FakeTokenizer()
    rows = [{'text': 'Write the character space.\n .'}]
    acc, hits, total = cpl.exact_match(model, tok, rows, max_new_tokens=5)
    assert hits == 1, f'space answer not scored: hits={hits}, total={total}'
    assert acc == 1.0, f'space accuracy not 1.0: acc={acc}'


def test_control_dataset_length_matched():
    """Control answers must have the same length as training answers,
    and no control answer may equal its training answer."""
    import json
    from pathlib import Path
    train = {}
    for l in Path('datasets/curricula/character_pilot/train.jsonl').read_text().splitlines():
        if l.strip():
            r = json.loads(l)
            train[r['id']] = r
    ctrl = {}
    for l in Path('datasets/curricula/character_pilot_control/train.jsonl').read_text().splitlines():
        if l.strip():
            r = json.loads(l)
            ctrl[r['id']] = r

    # Equal dataset sizes
    assert len(train) == len(ctrl) == 148, (
        f'size mismatch: train={len(train)} control={len(ctrl)}')

    # Complete ID coverage: every training row has a control counterpart
    for train_id in train:
        ctrl_id = train_id.replace('char-train', 'char-ctrl')
        assert ctrl_id in ctrl, f'missing control row for: {train_id}'

    # Every control row maps to a train row
    for ctrl_id, crow in ctrl.items():
        train_id = ctrl_id.replace('char-ctrl', 'char-train')
        assert train_id in train, f'orphan control id: {ctrl_id}'
        trow = train[train_id]
        t_ans = trow['text'].split('\n')[-1]
        c_ans = crow['text'].split('\n')[-1]
        # No correct answer retained
        assert t_ans != c_ans, f'control retains correct answer: {train_id} -> {t_ans!r}'
        # Length matched
        assert len(t_ans) == len(c_ans), (
            f'length mismatch: {train_id} train={len(t_ans)} ctrl={len(c_ans)} '
            f'{t_ans!r} vs {c_ans!r}')
