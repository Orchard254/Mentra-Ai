"""Post-selection diagnostic: familiar structures with held-out vocabulary.

Uses validation lexemes only; NEVER consults final test structures or terms.
This contrasts lexical transfer with syntactic transfer on the same lexemes.
"""
import argparse
import json
from pathlib import Path

import torch

from .model import MentraLM, ModelConfig
from .syntax_curriculum import TRAIN_TEMPLATES, QUESTION, make_examples, score
from .tokenizer import ByteTokenizer


def validation_on_familiar_templates(datasets: dict) -> list[dict]:
    """Reconstruct the held-out validation pairs using training-style syntax."""
    val = datasets["val"]
    # Val questions are grouped in exactly the same lexical pair/template order.
    # Extract each actor and action from its corresponding span answer, not sentence text.
    pairs = list(dict.fromkeys((who[1], action[1]) for who, action in zip(val["who"], val["action"])))
    transformed = []
    for template in TRAIN_TEMPLATES:
        by_skill = {"who": [], "action": []}
        for actor, action in pairs:
            sentence = template.format(actor=actor, action=action)
            for skill, answer in (("who", actor), ("action", action)):
                by_skill[skill].append((sentence + "\n" + QUESTION[skill], answer, skill, sentence))
        transformed.append((template, by_skill))
    return transformed


def run(checkpoint: str, *, seed: int = 707, train_terms: int = 300,
        eval_terms: int = 48, train_pairs: int = 320) -> dict:
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = MentraLM(ModelConfig(**ckpt["config"]))
    model.load_state_dict(ckpt["model"])
    token = ByteTokenizer()
    ds, _ = make_examples(seed, train_terms, eval_terms, train_pairs)
    from .syntax_curriculum import VALIDATION_TEMPLATES
    by_template = {}
    for template, questions in validation_on_familiar_templates(ds):
        by_template[template] = score(model, questions, token)
    validation_unseen = score(model, ds["val"], token)
    return {"checkpoint": checkpoint, "seen_syntax_heldout_lexemes": by_template,
            "unseen_syntax_heldout_lexemes": validation_unseen,
            "diagnostic_scope": "Only validation lexemes; final test not accessed"}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", default="checkpoints/mentra-v0.7-syntax.pt")
    p.add_argument("--output", default="reports/syntax_v0.7_diagnostic.json")
    args = p.parse_args()
    torch.set_num_threads(2)
    result = run(args.checkpoint)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
