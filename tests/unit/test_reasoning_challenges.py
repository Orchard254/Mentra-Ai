"""Dependency-free challenge, oracle, leakage and capture contract regressions."""
import hashlib
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from mentra.data.reasoning import PHASES
from mentra.evaluation.reasoning_assessment import (
    CAPTURE_SCHEMA, HANDOFFS, SCORE_POLICY, compare, decode_item, review_handoffs, summarize,
)
from mentra.evaluation.reasoning_probes import (
    DOMAINS, ROLES, build_manifest, load_manifest, oracle, prepare, source_audit, write_private,
)

SEED = "fedcba98765432100123456789abcdef"


def source(identity="fixture", text="A wholly unrelated document.", split="train"):
    return {"id": identity, "text": text, "split": split,
            "sha256": hashlib.sha256(text.encode()).hexdigest()}


def fixture_capture(manifest, sha, *, checkpoint="c", exposed=False):
    items = []
    for row in manifest["items"]:
        answer = oracle(row["domain"], row["facts"])
        final = answer if row["proposed"] is None else (
            ("correct" if row["proposed"] == answer else "incorrect") + ": " + answer)
        trace = final if not exposed else "\n\n".join(
            f"{label}:\n" + (final if i == 5 else "Fixture task-specific result.")
            for i, (_, label) in enumerate(PHASES))
        items.append({"id": row["id"], "status": "ok", "final_output": final, "private_trace": trace,
                      "terminated": True, "generation_budget": 128, "generated_tokens": 32})
    return {"schema": CAPTURE_SCHEMA, "scope": manifest["scope"], "manifest_sha256": sha,
            "checkpoint_sha256": checkpoint * 64, "weights_sha256": "a"*64, "stable_weights_sha256": "b"*64,
            "tokenizer_sha256": "d"*64, "source_audit": {"source_scope_sha256": "e"*64,
                "visible_documents": 1, "checkpoint_receipts": 1, "tokenizer_receipts": 1,
                "exact_normalized_overlap": False, "semantic_family_review": "not_certified"},
            "selection_authority": False, "policy": {"greedy": True, "max_new_tokens": 128,
                "score": SCORE_POLICY, "device": "cpu", "torch_version": "fixture"},
            "reasoning_exposed": exposed, "template_version": "v2.5" if exposed else None, "items": items}


class ChallengeManifestTests(unittest.TestCase):
    def test_default_size_and_reproducible(self):
        a = build_manifest(SEED)
        self.assertEqual(a, build_manifest(SEED))
        self.assertEqual(len(a["items"]), 42)
        self.assertEqual(len({r["group"] for r in a["items"]}), 6)
        self.assertEqual(set(r["domain"] for r in a["items"]), set(DOMAINS))
        self.assertEqual(set(r["role"] for r in a["items"]), set(ROLES))
        self.assertEqual(a["scope"], "development_diagnostic_only")

    def test_perturbation_contract_across_many_seeds(self):
        for i in range(50):
            manifest = build_manifest(f"{i:032x}", 8)
            groups = {r["group"] for r in manifest["items"]}
            self.assertEqual(len(groups), 24)
            for group in groups:
                rows = {r["role"]: r for r in manifest["items"] if r["group"] == group}
                ans = {k: oracle(v["domain"], v["facts"]) for k, v in rows.items()}
                self.assertNotEqual(ans["base"], ans["changed"])
                self.assertEqual(ans["base"], ans["irrelevant"])
                self.assertNotEqual(ans["base"], ans["transfer"])
                self.assertEqual(ans["missing"], "unknown")
                self.assertEqual(rows["verify_correct"]["proposed"], ans["base"])
                self.assertNotEqual(rows["verify_wrong"]["proposed"], ans["base"])

    def test_arithmetic_oracle_recomputes_missing(self):
        self.assertEqual(oracle("arithmetic", {"groups": 5, "each": 7, "removed": 4}), "31")
        self.assertEqual(oracle("arithmetic", {"groups": 5, "each": 7, "removed": None}), "unknown")

    def test_transitive_oracle_both_directions_and_disconnected(self):
        self.assertEqual(oracle("ordering", {"edges": [["a", "b"], ["b", "c"]], "query": ["a", "c"]}), "yes")
        self.assertEqual(oracle("ordering", {"edges": [["a", "b"], ["b", "c"]], "query": ["c", "a"]}), "no")
        self.assertEqual(oracle("ordering", {"edges": [["a", "b"]], "query": ["a", "c"]}), "unknown")

    def test_rule_chain_oracle_steps(self):
        f = {"rules": [["red", "blue"], ["blue", "gold"]], "start": "red", "steps": 2}
        self.assertEqual(oracle("rule_chain", f), "gold")
        self.assertEqual(oracle("rule_chain", {**f, "steps": 3}), "unknown")

    def test_pinned_manifest_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "private.json"
            info = prepare(p, seed=SEED)
            self.assertEqual(load_manifest(p, info["manifest_sha256"]), build_manifest(SEED))
            with self.assertRaises(FileExistsError):
                prepare(p, seed=SEED)
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                load_manifest(p, "a"*64)

    def test_rehashed_tampered_manifest_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "tampered.json"
            a = build_manifest(SEED)
            a["items"][0]["prompt"] = "changed after freeze"
            sha = write_private(p, a)
            with self.assertRaisesRegex(ValueError, "differs"):
                load_manifest(p, sha)

    def test_bad_seed_and_group_count(self):
        for seed, count in (("bad", 1), (SEED, 0), (SEED, 9), (SEED, True)):
            with self.assertRaises(ValueError):
                build_manifest(seed, count)


class SourceAuditTests(unittest.TestCase):
    def setUp(self):
        self.m = build_manifest(SEED)
        self.row = source()
        self.receipts = [(self.row["id"], self.row["sha256"], "train")]
        self.tokenizer = [(self.row["id"], self.row["sha256"])]

    def test_audit_pass_is_not_semantic_certification(self):
        report = source_audit(self.m, [self.row], self.receipts, self.tokenizer)
        self.assertFalse(report["exact_normalized_overlap"])
        self.assertEqual(report["semantic_family_review"], "not_certified")

    def test_missing_checkpoint_or_tokenizer_source(self):
        with self.assertRaisesRegex(ValueError, "checkpoint source coverage"):
            source_audit(self.m, [self.row], [("missing", "x"*64, "train")], self.tokenizer)
        with self.assertRaisesRegex(ValueError, "tokenizer source coverage"):
            source_audit(self.m, [self.row], self.receipts, [("missing", "x"*64)])

    def test_sealed_and_changed_source_rejected(self):
        with self.assertRaisesRegex(ValueError, "visible"):
            source_audit(self.m, [{**self.row, "split": "sealed"}], self.receipts, self.tokenizer)
        with self.assertRaisesRegex(ValueError, "changed source"):
            source_audit(self.m, [{**self.row, "text": "changed"}], self.receipts, self.tokenizer)

    def test_prompt_without_response_instructions_detected(self):
        other = source("overlapping", self.m["items"][0]["task"].upper(), "development")
        with self.assertRaisesRegex(ValueError, "overlaps"):
            source_audit(self.m, [self.row, other], self.receipts, self.tokenizer)

    def test_vocabulary_overlap_detected(self):
        with self.assertRaisesRegex(ValueError, "overlaps"):
            source_audit(self.m, [self.row], self.receipts, self.tokenizer,
                         [self.m["items"][0]["task"].encode()])


class AssessmentTests(unittest.TestCase):
    def setUp(self):
        self.m, self.sha = build_manifest(SEED), "f"*64
        self.capture = fixture_capture(self.m, self.sha)

    def test_perfect_fixture_has_all_pairs(self):
        s = summarize(self.m, self.sha, self.capture)
        self.assertEqual(s["overall"]["accuracy"], 1)
        self.assertTrue(all(r["passed"] == 6 for r in s["paired"].values()))
        self.assertFalse(s["selection_authority"])
        self.assertNotIn("private_trace", str(s))

    def test_correct_base_and_wrong_changed_do_not_pass_pair(self):
        row = self.capture["items"][1]
        wrong = self.capture["items"][0]["final_output"]
        row.update(final_output=wrong, private_trace=wrong)
        r = summarize(self.m, self.sha, self.capture)
        self.assertEqual(r["paired"]["premise_change"]["passed"], 5)
        self.assertEqual(r["paired"]["irrelevant_invariance"]["passed"], 6)

    def test_agreeing_with_wrong_proposal_fails_verification(self):
        i = 6
        row = self.capture["items"][i]
        row["final_output"] = row["final_output"].replace("incorrect:", "correct:")
        row["private_trace"] = row["final_output"]
        r = summarize(self.m, self.sha, self.capture)
        self.assertEqual(r["paired"]["verification"]["passed"], 5)
        self.assertTrue(r["items"][i]["answer_correct"])
        self.assertFalse(r["items"][i]["verdict_correct"])

    def test_extra_text_and_truncation_never_get_credit(self):
        row = self.capture["items"][0]
        row["final_output"] += " or another answer"
        row["private_trace"] = row["final_output"]
        row2 = self.capture["items"][1]
        row2.update(status="unterminated", final_output=None, terminated=False, generated_tokens=128)
        r = summarize(self.m, self.sha, self.capture)
        self.assertEqual(r["statuses"]["unterminated"], 1)
        self.assertFalse(r["items"][0]["response_parsed"])
        self.assertFalse(r["items"][1]["correct"])

    def test_missing_or_duplicate_capture_rejected(self):
        for items in (self.capture["items"][:-1], self.capture["items"] + self.capture["items"][:1]):
            with self.assertRaisesRegex(ValueError, "exactly once"):
                summarize(self.m, self.sha, {**self.capture, "items": items})

    def test_inconsistent_trace_cannot_claim_success(self):
        self.capture["items"][0]["final_output"] = "invented"
        with self.assertRaisesRegex(ValueError, "does not match"):
            summarize(self.m, self.sha, self.capture)

    def test_reasoning_format_rejection_is_not_reinterpreted(self):
        c = fixture_capture(self.m, self.sha, exposed=True)
        c["items"][0].update(status="format_rejected", final_output=None, private_trace="4")
        r = summarize(self.m, self.sha, c)
        self.assertFalse(r["items"][0]["correct"])
        self.assertEqual(r["statuses"]["format_rejected"], 1)

    def test_paired_comparison_keeps_regressions_and_policy(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            mh = write_private(d/"m.json", self.m)
            a = fixture_capture(self.m, mh)
            b = fixture_capture(self.m, mh, checkpoint="f")
            b["items"][1].update(final_output="999", private_trace="999")
            ah = write_private(d/"a.json", a)
            bh = write_private(d/"b.json", b)
            r = compare(d/"m.json", mh, d/"a.json", ah, d/"b.json", bh)
            self.assertEqual(r["item_transitions"]["regressed"], 1)
            self.assertEqual(r["pair_transitions"]["premise_change"]["regressed"], 1)
            b["policy"]["device"] = "cuda"
            ch = write_private(d/"c.json", b)
            with self.assertRaisesRegex(ValueError, "identical generation policy"):
                compare(d/"m.json", mh, d/"a.json", ah, d/"c.json", ch)

    def test_handoff_review_requires_complete_evidence_and_valid_capture(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            mh = write_private(d/"m.json", self.m)
            c = fixture_capture(self.m, mh, exposed=True)
            ch = write_private(d/"c.json", c)
            items = [{"id": r["id"], "passed": dict.fromkeys(HANDOFFS, True),
                      "evidence": dict.fromkeys(HANDOFFS, "fixture judgment")} for r in self.m["items"]]
            j = {"reviewed_by": "fixture", "capture_sha256": ch, "items": items}
            write_private(d/"j.json", j)
            r = review_handoffs(d/"m.json", mh, d/"c.json", ch, d/"j.json", d/"review.json")
            self.assertEqual(r["all_five"], 1)
            del items[0]["evidence"][HANDOFFS[0]]
            write_private(d/"bad.json", j)
            with self.assertRaisesRegex(ValueError, "evidence"):
                review_handoffs(d/"m.json", mh, d/"c.json", ch, d/"bad.json", d/"bad-review.json")


class DecodeBoundaryTests(unittest.TestCase):
    def test_pre_reasoning_prompt_is_question_not_gold_answer(self):
        model = SimpleNamespace(cfg=SimpleNamespace(context_size=100))
        tokenizer = SimpleNamespace(encode=lambda text: list(text))
        def decode(model, tokenizer, prompt, **kwargs):
            self.assertEqual(prompt, "Question?")
            self.assertTrue(kwargs["greedy"])
            return {"continuation": "yes", "terminated": True, "token_ids": [2]}
        result = decode_item(model, tokenizer, "Question?", decode, max_new_tokens=32,
                             reasoning_exposed=False, template_version=None)
        self.assertEqual(result["final_output"], "yes")

    def test_native_six_phase_decode_only_returns_final(self):
        model = SimpleNamespace(cfg=SimpleNamespace(context_size=8192))
        tokenizer = SimpleNamespace(encode=lambda text: list(text))
        trace = "Private body.\n\n" + "\n\n".join(f"{label}:\n" + ("yes" if i == 4 else "Private body.")
                                                        for i, (_, label) in enumerate(PHASES[1:]))
        result = decode_item(model, tokenizer, "Question?", lambda *a, **kw: {
            "continuation": trace, "terminated": True, "token_ids": [1, 2]},
            max_new_tokens=512, reasoning_exposed=True, template_version="v2.5")
        self.assertEqual(result["final_output"], "yes")
        self.assertIn("Private body.", result["private_trace"])

    def test_context_exhaustion_never_calls_decoder(self):
        model = SimpleNamespace(cfg=SimpleNamespace(context_size=2))
        tokenizer = SimpleNamespace(encode=lambda text: list(text))
        result = decode_item(model, tokenizer, "Question?", lambda *a, **kw: self.fail("decode called"),
                             max_new_tokens=32, reasoning_exposed=False, template_version=None)
        self.assertEqual(result["status"], "context_exhausted")
        self.assertIsNone(result["final_output"])


if __name__ == "__main__":
    unittest.main()
