"""Exercise the proposal-first fast path and full-document fallback."""
import unittest
from unittest.mock import Mock

from voting_nli.cases import Case, Passage
from voting_nli.nli import Classifier
from voting_nli.nli.cli import predict_case


USAGE = {"input_tokens": 10, "output_tokens": 1, "inference_time_ms": 3}
SUPPORT = '{"label":0,"citations":[1]}'
NEUTRAL = '{"label":1,"citations":[]}'


class ProposalFirstTest(unittest.TestCase):
    def run_claim(self, *answers, vote="VAT"):
        model = Mock()
        model.get_response.side_effect = [
            a if isinstance(a, Exception) else (a, USAGE) for a in answers
        ]
        pages = [Passage("p4:0", 4, "VAT rises."), Passage("p6:0", 6, "Unrelated text.")]
        case = Case("case-A", "VAT rises. Unrelated text.", "VAT rises.", vote, pages,
                    ((1, "VAT", 4), (1, "Other", 6)))
        trace = {}
        row = predict_case(Classifier(model, proposal_first=True), case, trace=trace)
        prompts = [call.args[0] for call in model.get_response.call_args_list]
        self.assertEqual(len(prompts), len(answers))
        return row, trace, prompts

    def test_confirmed_verdict_skips_full_document(self):
        for label in (0, 2):
            row, trace, prompts = self.run_claim(SUPPORT.replace("0", str(label)), str(label))
            self.assertFalse(trace["fallback"])
            self.assertEqual(row["label"], label)
            self.assertEqual(row["evidence"], [{"page": 4, "text": "VAT rises."}])
            self.assertNotIn("Unrelated text", "".join(prompts))

    def test_missing_scope_goes_straight_to_full_booklet(self):
        for title in (None, "Not in outline"):
            row, trace, prompts = self.run_claim("0", '["p4:0"]', vote=title)
            self.assertEqual(trace["reason"], "no_scope")
            self.assertIn("Unrelated text", prompts[0])
            self.assertEqual(row["metrics"]["input_tokens"], 20)

    def test_inconclusive_scopes_fall_back_once_and_include_attempted_usage(self):
        for replies in [(NEUTRAL,), (SUPPORT, "2"), (SUPPORT, "1"), ("bad", "bad")]:
            row, trace, prompts = self.run_claim(*replies, "1")
            self.assertTrue(trace["fallback"])
            self.assertIn("Unrelated text", prompts[-1])
            self.assertEqual(row["evidence"], [])
            self.assertEqual(row["metrics"]["input_tokens"], 10 * len(prompts))

    def test_timeout_keeps_unknown_usage_unknown(self):
        row, trace, _ = self.run_claim(TimeoutError(), "1")
        self.assertTrue(trace["fallback"])
        self.assertIsNone(row["metrics"]["input_tokens"])
