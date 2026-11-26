"""Pure parser checks for the read-only training-exposure audit."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))

import binding_exposure_audit as audit


def test_parse_triplet_covers_all_three_training_third_fact_forms():
    third_forms = (
        'The bird is in the animal group.',
        'The bird belongs to the animal group.',
        'The bird is a member of the animal group.',
    )
    for third in third_forms:
        text = f'vond is a young hen. The hen is a bird. {third} Is vond in the animal group?\nyes.'
        assert audit.parse_triplet(text) == ('vond', 'animal', 'yes')


def test_parse_triplet_records_broken_chain_negative_polarity():
    text = ('vond is a young hen. The hen is a bird. The dog is in the pet group. '
            'Is vond in the pet group?\nno.')
    assert audit.parse_triplet(text) == ('vond', 'pet', 'no')


def test_parse_triplet_rejects_a_mismatched_chain():
    text = ('vond is a young hen. The hen is a bird. The dog is in the pet group. '
            'Is vond in the animal group?\nyes.')
    assert audit.parse_triplet(text) is None


def test_parse_direct_covers_all_two_hop_and_category_templates():
    samples = (
        ('crut is a young duck. The duck is a bird. Is crut a bird?\nyes.', ('crut', 'bird', 'yes')),
        ('spat is a amphibian. Is spat a insect?\nno.', ('spat', 'insect', 'no')),
        ('morv belongs to the mammal group. Does morv belong to the tree group?\nno.',
         ('morv', 'tree', 'no')),
        ('thup is an example of a tool. Is thup an example of a garment?\nno.',
         ('thup', 'garment', 'no')),
        ('jeb is one of the bird. Is jeb one of the fish?\nno.', ('jeb', 'fish', 'no')),
    )
    for text, expected in samples:
        assert audit.parse_direct(text) == expected


def test_audit_reproduces_the_accepted_receipts_and_taught_pairs():
    ledger = ROOT / 'output/academy/ledger/accepted.json'
    if not ledger.is_file():
        pytest.skip('protected accepted ledger not provisioned; restore from authorized store')
    payload = audit.build_exposure()
    assert payload['receipt_verified_rows'] >= 2100
    assert 'blem|animal' in payload['pairs']
    assert 'yes' in payload['pairs']['blem|animal']
