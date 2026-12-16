"""Behavioral checks for the optional Task A conflict rules and quote review."""
import unittest
from unittest.mock import Mock

from voting_nli.cases import Case, Passage
from voting_nli.nli.classifier import Classifier
from voting_nli.nli.cli import predict_case
from voting_nli.nli.scoped import CONFLICT_RULES


PAGE = Passage("p4:0", 4, "The government supports raising VAT to 8.1%.")
CASE = Case("sample-A", PAGE.text, "The measure changes retirement age.", "VAT",
            [PAGE], ((1, "VAT", 4), (1, "Other", 6)))
NEUTRAL = '{"label":1,"citations":[]}'
CONFLICT = '{"label":2,"citations":[1]}'
USAGE = {"input_tokens": 10, "output_tokens": 1, "inference_time_ms": 2}


def run_case(variant, *responses, case=CASE, retriever=None):
    model = Mock()
    model.get_response.side_effect = [
        x if isinstance(x, Exception) else (x, USAGE) for x in responses
    ]
    trace = {}
    result = predict_case(Classifier(model, variant=variant), case, trace=trace, retriever=retriever)
    return result, trace, [call.args[0] for call in model.get_response.call_args_list]


class NeutralClassificationTest(unittest.TestCase):
    def test_prompts_change_only_at_the_requested_stages(self):
        for variant in "ABCDEFG":
            with self.subTest(variant=variant):
                result, trace, prompts = run_case(variant, "1", NEUTRAL)
                self.assertEqual(len(prompts), 2)
                self.assertEqual(CONFLICT_RULES in prompts[0], variant != "A")
                self.assertEqual(CONFLICT_RULES in prompts[1], variant in "CDEF")
                self.assertEqual(result["label"], 1)
                self.assertNotIn("trace", result)
                self.assertEqual(trace["final_label"], 1)
        for example in ("VAT rises to 9%", "retirement age", "opposition support", "government rejection"):
            self.assertIn(example, CONFLICT_RULES)

    def test_neutral_requires_both_scoped_disagreement_and_independent_review(self):
        for variant in "ABC":
            result, _, prompts = run_case(variant, "2", '["p4:0"]', NEUTRAL)
            self.assertEqual((result["label"], len(prompts)), (2, 3))
        result, trace, prompts = run_case("D", "2", '["p4:0"]', NEUTRAL, "1")
        self.assertEqual((result["label"], result["evidence"]), (1, []))
        self.assertEqual(result["metrics"]["input_tokens"], 40)
        self.assertEqual([trace[k] for k in ("initial_label", "scoped_label", "verification_label", "final_label")],
                         [2, 1, 1, 1])
        self.assertIn(PAGE.text, prompts[-1])
        self.assertIn(CASE.claim, prompts[-1])

    def test_unconfirmed_neutral_preserves_verdict_and_quotes(self):
        for answer in ("0", "2", "1 because...", "", None, TimeoutError()):
            with self.subTest(answer=answer):
                result, trace, prompts = run_case("D", "2", '["p4:0"]', NEUTRAL, answer)
                self.assertEqual((result["label"], len(prompts)), (2, 4))
                self.assertEqual(result["evidence"], [{"page": 4, "text": PAGE.text}])
                self.assertEqual(trace["final_label"], 2)
                if isinstance(answer, TimeoutError):
                    self.assertIsNone(result["metrics"]["input_tokens"])

    def test_no_extra_review_without_dispute_or_valid_citations(self):
        for initial, ids, scoped, expected in [
            ("2", '["p4:0"]', CONFLICT, 2), ("0", '["p4:0"]', NEUTRAL, 0), ("2", "[]", NEUTRAL, 1)
        ]:
            retriever = Mock()
            result, _, prompts = run_case("E", initial, ids, scoped, retriever=retriever)
            self.assertEqual((result["label"], len(prompts)), (expected, 3))
            retriever.retrieve.assert_not_called()

    def test_missing_scope_is_not_neutral(self):
        case = Case("sample-A", PAGE.text, CASE.claim, "No bookmark", [PAGE])
        result, trace, prompts = run_case("D", "2", '["p4:0"]', case=case)
        self.assertEqual((result["label"], len(prompts)), (2, 2))
        self.assertIsNone(trace["scoped_label"])

    def test_protection_only_applies_to_initial_neutral_and_scoped_contradiction(self):
        result, trace, prompts = run_case("F", "1", CONFLICT)
        self.assertEqual((result["label"], result["evidence"], len(prompts)), (1, [], 2))
        self.assertEqual(trace["reason"], "protected_neutral")
        self.assertIsNone(trace["verification_label"])
        result, _, _ = run_case("F", "1", '{"label":0,"citations":[1]}', "0")
        self.assertEqual(result["label"], 0)
        result, _, _ = run_case("F", "2", "[]", CONFLICT, "2")
        self.assertEqual(result["label"], 2)

    def test_original_scope_with_neutral_protection_skips_review_in_both_directions(self):
        result, trace, prompts = run_case("G", "1", CONFLICT)
        self.assertEqual((result["label"], trace["reason"], len(prompts)), (1, "protected_neutral", 2))
        result, _, prompts = run_case("G", "2", '["p4:0"]', NEUTRAL)
        self.assertEqual((result["label"], len(prompts)), (2, 3))

    def test_existing_scoped_override_is_traced(self):
        result, trace, prompts = run_case("D", "1", CONFLICT, "2")
        self.assertEqual((result["label"], len(prompts)), (2, 3))
        self.assertEqual(trace["reason"], "scoped_override")
        self.assertEqual(trace["verification_label"], 2)

    def test_retrieval_is_bounded_to_three_in_scope_excerpts(self):
        retriever = Mock()
        retriever.retrieve.return_value = [Passage("p6:0", 6, "Neighboring proposal")] + [
            Passage(f"p5:{n}", 5, f"Detail {n}") for n in range(4)
        ]
        result, trace, prompts = run_case("E", "2", '["p4:0"]', NEUTRAL, "2", retriever=retriever)
        self.assertEqual(trace["retrieved_count"], 3)
        self.assertIn("Detail 2", prompts[-1])
        self.assertNotIn("Detail 3", prompts[-1])
        self.assertNotIn("Neighboring proposal", prompts[-1])
        self.assertEqual(result["label"], 2)
        self.assertEqual(len(prompts), 4)

    def test_retrieval_failure_uses_original_quotes(self):
        retriever = Mock()
        retriever.retrieve.side_effect = RuntimeError("offline")
        args = ("2", '["p4:0"]', NEUTRAL, "1")
        result, trace, prompts = run_case("E", *args, retriever=retriever)
        baseline, _, original = run_case("D", *args)
        self.assertEqual((result, prompts), (baseline, original))
        self.assertEqual(trace["retrieval_error"], "RuntimeError")

    def test_task_b_and_dialogue_do_not_use_experimental_prompt(self):
        for variant in ("A", "E"):
            case = Case("sample-B", PAGE.text, CASE.claim)
            _, _, prompts = run_case(variant, "1", case=case)
            self.assertNotIn(CONFLICT_RULES, prompts[0])
            model = Mock()
            model.get_response.return_value = ("1", USAGE)
            Classifier(model, variant=variant).classify(PAGE.text, CASE.claim, claim_context="Dialogue")
            self.assertNotIn(CONFLICT_RULES, model.get_response.call_args.args[0])
