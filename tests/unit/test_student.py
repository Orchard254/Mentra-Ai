"""Native student interface checks, not learning qualification."""
import torch

from mentra.inference.language import sample
from mentra.inference.student import Student, problem_prompt
from mentra.tokenization.bpe import ByteBPE
from mentra.training.language import LanguageOptions


def small_options(**kwargs):
    return LanguageOptions(experiment=True, model={"vocab_size": 260, "context_size": 256,
        "n_layers": 1, "d_model": 16, "n_heads": 2, "intermediate": 32},
        sequence_length=256, device="cpu", total_steps=2, **kwargs)


def test_actual_student_generation():
    torch.set_num_threads(1)
    student = Student(small_options(), ByteBPE((), (("fixture", "0" * 64),)))
    response = student.respond("Copy ab", limit=3)
    assert response == sample(student.model, student.tokenizer, problem_prompt("Copy ab"), max_new_tokens=3)
    assert response["token_ids"]
    assert "Guidance" not in response["prompt"]
