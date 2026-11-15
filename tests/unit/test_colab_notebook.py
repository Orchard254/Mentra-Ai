import ast
import json
import re
from pathlib import Path


def test_colab_notebook_is_pinned_output_free_and_candidate_only():
    root = Path(__file__).resolve().parents[2]
    notebook = json.loads((root / 'notebooks/mentra_v2_colab.ipynb').read_text())
    code = ''
    for cell in notebook['cells']:
        if cell['cell_type'] == 'code':
            text = ''.join(cell['source']); ast.parse(text); code += text
            assert not cell['outputs'] and cell['execution_count'] is None
    assert re.search(r"SOURCE_COMMIT = '[0-9a-f]{40}'", code)
    assert "resolve_device('cuda')" in code and 'real_weight_update' in code
    assert 'continuity_trial' in code and 'accepted_checkpoint_unchanged' in code
    assert 'restore_snapshot' in code and 'file_hash(BACKUP_ZIP) == expected' in code
    assert 'accept-root' not in code and 'fit-tokenizer' not in code
