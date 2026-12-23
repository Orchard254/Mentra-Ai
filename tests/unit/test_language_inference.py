import pytest
import torch

from mentra.inference import language as inference_language
from mentra.inference.language import generate, render_final_output, sample_reasoning


def test_standalone_deterministic_model_only_generation(trained_language):
    _, _, report = trained_language
    a = generate(report['checkpoint'], 'A', max_new_tokens=8)
    b = generate(report['checkpoint'], 'A', max_new_tokens=8)
    assert a == b
    assert a['source'] == 'unedited native V2 model output'
    assert a['profile'] == 'smoke'
    assert all(t not in (0, 1, 3) for t in a['token_ids'])



def _valid_trajectory():
    return "\n\n".join((
        "Intent Recognition:\nIdentify a calculation task.\nPHASE OUTPUT Task and goal identified.",
        "Conceptual Analysis:\nKnown: addition is required.\nPHASE OUTPUT Required knowledge is available.",
        "Step-by-Step Reasoning:\nAdd the two values.\nPHASE OUTPUT The computation is complete.",
        "Comparative Analysis:\nNot applicable: no alternatives are involved.\nPHASE OUTPUT Comparison is not useful.",
        "Validation:\nRecheck the sum and the original request.\nOutcome: Accomplished.\nPHASE OUTPUT The sum and request are validated.",
        "Final Answer:\nThe answer is 4.",
    ))


def test_phase6_renderer_returns_only_final_output():
    rendered = render_final_output(_valid_trajectory())
    assert rendered == "The answer is 4."
    assert "Intent Recognition" not in rendered
    assert "Conceptual Analysis" not in rendered
    assert "Step-by-Step Reasoning" not in rendered
    assert "Validation" not in rendered


@pytest.mark.parametrize("trajectory", [
    "Intent Recognition:\nwork\n\nConceptual Analysis:\nknowledge",
    _valid_trajectory().replace("Conceptual Analysis:", "Comparative Analysis:", 1),
    _valid_trajectory().replace("Validation:\n", "Validation:\n\nFinal Answer:\nleaked\n\n", 1),
    _valid_trajectory().rsplit("Final Answer:\n", 1)[0] + "Final Answer:\n",
])
def test_phase6_renderer_fails_closed_on_malformed_trajectory(trajectory):
    with pytest.raises(ValueError, match="final output withheld"):
        render_final_output(trajectory)


def test_reasoning_sampler_returns_phase6_only_and_omits_intermediate_token_ids():
    from pathlib import Path
    from mentra.tokenization.bpe import ByteBPE
    tokenizer_path = Path(__file__).resolve().parents[1] / "fixtures" / "mentra-frozen-tokenizer.json"
    tokenizer = ByteBPE.load(tokenizer_path)
    body = "\n\n".join((
        "Identify a calculation task.",
        "Conceptual Analysis:\nKnown: addition is required.",
        "Step-by-Step Reasoning:\nAdd the two values.",
        "Comparative Analysis:\nNot applicable: no alternatives are involved.",
        "Validation:\nRecheck the sum.\nOutcome: Accomplished.",
        "Final Answer:\nThe answer is 4.",
    ))
    scripted_tokens = [*tokenizer.encode(body), 2]

    class ScriptedModel:
        _mentra_reasoning_exposed = True
        training = False
        cfg = type("Cfg", (), {"context_size": 8192})()

        def __init__(self):
            self.position = 0
            self.parameter = torch.nn.Parameter(torch.zeros(1))

        def parameters(self):
            return iter([self.parameter])

        def train(self, mode):
            self.training = bool(mode)

        def eval(self):
            self.training = False

        def __call__(self, tokens):
            logits = torch.full((1, tokens.shape[1], tokenizer.vocab_size), -100.0)
            selected = scripted_tokens[min(self.position, len(scripted_tokens) - 1)]
            logits[0, -1, selected] = 100.0
            self.position += 1
            return (logits,)

    result = sample_reasoning(
        ScriptedModel(), tokenizer, "Compute 2 + 2.",
        max_new_tokens=len(scripted_tokens), greedy=True,
    )
    assert result["continuation"] == "The answer is 4."
    assert result["final_output"] == "The answer is 4."
    assert result["terminated"] is True
    assert "token_ids" not in result
    assert "Identify a calculation task." not in str(result)
    assert "Validation:" not in str(result)


def test_reasoning_generation_fails_closed_when_trajectory_is_truncated():
    from pathlib import Path
    from mentra.tokenization.bpe import ByteBPE
    tokenizer = ByteBPE.load(Path(__file__).resolve().parents[1] / "fixtures" / "mentra-frozen-tokenizer.json")

    class TruncatedModel:
        _mentra_reasoning_exposed = True
        training = False
        cfg = type("Cfg", (), {"context_size": 8192})()

        def __init__(self):
            self.parameter = torch.nn.Parameter(torch.zeros(1))

        def parameters(self):
            return iter([self.parameter])

        def train(self, mode):
            self.training = bool(mode)

        def eval(self):
            self.training = False

        def __call__(self, tokens):
            token = tokenizer.encode("internal working")[0]
            logits = torch.zeros(1, tokens.shape[1], tokenizer.vocab_size)
            logits[0, -1, token] = 10.0
            return (logits,)

    with pytest.raises(ValueError, match="final output withheld"):
        sample_reasoning(TruncatedModel(), tokenizer, "Answer this.", max_new_tokens=4)


def test_generate_routes_reasoning_checkpoints_through_final_only_boundary(monkeypatch):
    state = {
        "curriculum_exposure": ("letters", "reasoning"),
        "protocol": {"stages": ("reasoning",)},
        "weights_sha256": "a" * 64,
        "config": {"profile": "student"},
    }
    class Model:
        pass
    monkeypatch.setattr(inference_language, "load", lambda _path: state)
    monkeypatch.setattr(inference_language, "restore_model", lambda _state: Model())
    monkeypatch.setattr(inference_language, "tokenizer_from_state", lambda _state: object())
    def protected_final_only(_model, _tokenizer, question, **_kwargs):
        assert _model._mentra_reasoning_exposed is True
        return {
            "prompt": question, "continuation": "safe final", "final_output": "safe final",
            "source": "native V2 six-phase generation; Phase 6 only",
        }

    monkeypatch.setattr(inference_language, "sample_reasoning", protected_final_only)
    result = generate("checkpoint.pt", "question", max_new_tokens=None)
    assert result["continuation"] == "safe final"
    assert result["source"].endswith("Phase 6 only")



def test_phase6_renderer_allows_explicit_loopback_repeats_in_phases_3_to_5():
    repeated = (
        "Step-by-Step Reasoning:\n"
        "LOOP-BACK — SECOND PASS: Recompute the addition independently.\n"
        "PHASE OUTPUT The second pass confirms the same result."
    )
    trajectory = _valid_trajectory().replace(
        "Comparative Analysis:", repeated + "\n\nComparative Analysis:", 1
    )
    assert render_final_output(trajectory) == "The answer is 4."


def test_phase6_renderer_rejects_unlabelled_phase3_repeat():
    trajectory = _valid_trajectory().replace(
        "Comparative Analysis:",
        "Step-by-Step Reasoning:\nA duplicate pass without loop-back labels.\n"
        "PHASE OUTPUT Still working.\n\nComparative Analysis:",
        1,
    )
    with pytest.raises(ValueError, match="final output withheld"):
        render_final_output(trajectory)


def test_phase6_renderer_rejects_phase1_repeat():
    trajectory = _valid_trajectory().replace(
        "Conceptual Analysis:",
        "Intent Recognition:\nLOOP-BACK — SECOND PASS: Repeat Phase 1.\n"
        "PHASE OUTPUT Repeated.\n\nConceptual Analysis:",
        1,
    )
    with pytest.raises(ValueError, match="final output withheld"):
        render_final_output(trajectory)


def test_phase6_renderer_allows_marked_phase5_second_pass():
    repeated = (
        "Validation:\nLOOP-BACK — SECOND PASS: Recheck the calculation.\n"
        "PHASE OUTPUT The second validation confirms the result."
    )
    trajectory = _valid_trajectory().replace(
        "Final Answer:", repeated + "\n\nFinal Answer:", 1
    )
    assert render_final_output(trajectory) == "The answer is 4."


def test_phase6_renderer_rejects_missing_internal_phase_output_line():
    trajectory = _valid_trajectory().replace(
        "PHASE OUTPUT Required knowledge is available.", ""
    )
    with pytest.raises(ValueError, match="PHASE OUTPUT"):
        render_final_output(trajectory)


def test_unmarked_legacy_response_remains_supported():
    text = "\n".join(line for line in _valid_trajectory().splitlines() if not line.startswith("PHASE OUTPUT"))
    assert render_final_output(text) == "The answer is 4."


@pytest.mark.parametrize("suffix", ["DATASET REVIEW ONLY", "PHASE 2 — KNOWLEDGE CHECK", "Validation: leaked"])
def test_renderer_withholds_internal_content_in_answer(suffix):
    with pytest.raises(ValueError, match="final output withheld"):
        render_final_output(_valid_trajectory() + "\n" + suffix)
