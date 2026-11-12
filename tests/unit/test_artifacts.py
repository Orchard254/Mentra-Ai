"""Unit gate: artifact atomic writes, hash and fail-closed checkpoint schema."""
import torch
import pytest
from mentra.artifacts.checkpoints import atomic_torch_save, file_sha256, load_checkpoint


def test_atomic_save_has_hash_but_rejects_unknown_schema(tmp_path):
    path = tmp_path / "test.pt"
    sha = atomic_torch_save({"marker": torch.ones(2)}, path)
    assert sha == file_sha256(path)
    assert len(sha) == 64
    with pytest.raises(ValueError, match="unsupported"):
        load_checkpoint(path)


def test_native_recovery_verifies_bytes_before_load_and_strict_weights(tmp_path,monkeypatch):
    import torch
    import pytest
    from mentra.artifacts import checkpoints as c
    from mentra.modeling.transformer import MentraLM,ModelConfig
    model=MentraLM(ModelConfig(context_size=16,d_model=16,n_layers=1,n_heads=2))
    opt=torch.optim.AdamW(model.parameters())
    x=torch.tensor([[65,66,67]])
    _,loss=model(x,x);loss.backward();opt.step()
    original=tmp_path/'original.pt';restored=tmp_path/'restored.pt'
    sha=c.atomic_torch_save(c.training_state(model=model,optimizer=opt,step=1,data={},training={},best_val_loss=1.),original)
    restored.write_bytes(original.read_bytes())
    fingerprint=c.model_weight_sha256(model)
    assert c.verify_checkpoint_recovery(restored,sha,fingerprint)['strict_load']
    loaded=c.model_from_checkpoint(c.load_checkpoint(restored),torch.device('cpu'))
    assert torch.equal(model(x)[0],loaded(x)[0])
    with pytest.raises(ValueError,match='fingerprint'):
        c.verify_checkpoint_recovery(restored,sha,'0'*64)
    restored.write_bytes(restored.read_bytes()+b'corruption')
    monkeypatch.setattr(c,'load_checkpoint',lambda *_:pytest.fail('corrupt bytes must never be loaded'))
    with pytest.raises(ValueError,match='file hash'):
        c.verify_checkpoint_recovery(restored,sha,fingerprint)
