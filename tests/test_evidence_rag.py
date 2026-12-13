"""Post-verdict evidence selection preserves the classification contract."""

import json
import unittest
from unittest.mock import Mock

from voting_nli.cases import Case, Passage
from voting_nli.nli.evidence_rag import _excerpts, augment_evidence


METRICS = {"input_tokens": 10, "output_tokens": 2, "inference_time_ms": 3}


class EvidenceRagTest(unittest.TestCase):
    def setUp(self):
        self.candidate = Passage("p6:0/0-19", 6, "The law takes effect in June.")
        self.case = Case("A", "Booklet reference.", "The law takes effect in June.", passages=[self.candidate])
        self.prediction = {
            "id": "A", "label": 0, "label_name": "entailment",
            "evidence": [{"page": page, "text": f"Baseline excerpt {page}."} for page in range(1, 6)],
            "metrics": METRICS,
        }
        self.retriever = Mock()
        self.retriever.retrieve.return_value = [self.candidate]
        self.model = Mock()

    def test_adds_verbatim_quote_without_changing_verdict_or_first_four(self):
        self.model.get_response.return_value = json.dumps({"id": self.candidate.id}), METRICS
        prediction, trace = augment_evidence(self.model, self.retriever, self.case, self.prediction)
        self.assertEqual([prediction["label"], prediction["label_name"]], [0, "entailment"])
        self.assertEqual(prediction["evidence"][:4], self.prediction["evidence"][:4])
        self.assertEqual(prediction["evidence"][4], {"page": self.candidate.page, "text": self.candidate.text})
        self.assertEqual(prediction["metrics"], {key: value * 2 for key, value in METRICS.items()})
        self.assertEqual(trace["selected_id"], self.candidate.id)

    def test_compares_original_fifth_quote_and_keeps_it_on_abstention(self):
        original = {"page": 12, "text": "This equals CHF 4–8 billion, or 1–2% of GDP."}
        self.prediction["evidence"][4] = original
        self.model.get_response.return_value = '{"id":null}', METRICS

        prediction, trace = augment_evidence(self.model, self.retriever, self.case, self.prediction)
        prompt = self.model.get_response.call_args.args[0]
        context = json.loads(prompt.split("Input:\n", 1)[1])

        self.assertEqual(context["original_fifth"], original)
        self.assertEqual(context["fixed_verdict"], self.prediction["label_name"])
        self.assertEqual(prediction["evidence"], self.prediction["evidence"])
        self.assertEqual(trace["status"], "abstained")

    def test_appends_quote_if_no_fifth_exists(self):
        self.prediction["evidence"].pop()
        self.model.get_response.return_value = json.dumps({"id": self.candidate.id}), METRICS

        prediction, _ = augment_evidence(self.model, self.retriever, self.case, self.prediction)
        context = json.loads(self.model.get_response.call_args.args[0].split("Input:\n", 1)[1])

        self.assertIsNone(context["original_fifth"])
        self.assertEqual(prediction["evidence"][:-1], self.prediction["evidence"])
        self.assertEqual(prediction["evidence"][-1], {"page": self.candidate.page, "text": self.candidate.text})

    def test_duplicate_candidate_cannot_displace_fifth_quote(self):
        self.prediction["evidence"][0]["text"] = self.candidate.text.upper() + "  "
        self.model.get_response.return_value = json.dumps({"id": self.candidate.id}), METRICS

        prediction, trace = augment_evidence(self.model, self.retriever, self.case, self.prediction)

        self.assertEqual(prediction["evidence"], self.prediction["evidence"])
        self.assertEqual(trace["status"], "invalid_response")

    def test_invalid_id_abstention_and_timeout_preserve_original_evidence(self):
        for answer, expected in (
            ('{"id":"unknown"}', "invalid_response"),
            ('{"id":null}', "abstained"),
            ("not valid JSON", "invalid_response"),
            (TimeoutError(), "selection_error"),
        ):
            with self.subTest(expected=expected, answer=answer):
                self.model.get_response.side_effect = [answer if isinstance(answer, Exception) else (answer, METRICS)]
                prediction, trace = augment_evidence(self.model, self.retriever, self.case, self.prediction)
                self.assertEqual(prediction["evidence"], self.prediction["evidence"])
                self.assertEqual(trace["status"], expected)

    def test_neutral_booklet_and_task_b_skip_retrieval(self):
        neutral = {**self.prediction, "label": 1, "label_name": "neutral", "evidence": []}
        self.assertEqual(augment_evidence(self.model, self.retriever, self.case, neutral), (neutral, None))
        reference = Case("B", "Reference.", "Claim.")
        self.assertEqual(
            augment_evidence(self.model, self.retriever, reference, self.prediction), (self.prediction, None),
        )
        self.model.get_response.assert_not_called()
        self.retriever.retrieve.assert_not_called()

    def test_excerpt_windows_keep_page_and_exact_pdf_substrings(self):
        text = " Heading with a date.\n\n" + " ".join(f"word{i}" for i in range(230))
        excerpts = _excerpts([Passage("p4:0", 4, text)])
        self.assertEqual(excerpts[0].text, "Heading with a date.")
        self.assertEqual(len({excerpt.id for excerpt in excerpts}), len(excerpts))
        self.assertGreater(len(excerpts), 2)
        for excerpt in excerpts:
            span = excerpt.id.split("/")[1]
            start, end = map(int, span.split("-"))
            self.assertEqual(excerpt.text, text[start:end])
            self.assertEqual(excerpt.page, 4)
            self.assertLessEqual(len(excerpt.text.split()), 120)
