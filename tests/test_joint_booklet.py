import json
import unittest
from unittest.mock import Mock

from voting_nli.cases import Passage
from voting_nli.nli import Classifier


class JointBookletTest(unittest.TestCase):
    def setUp(self):
        self.model = Mock()
        self.classifier = Classifier(self.model)
        self.passages = [Passage("p3:0", 3, "The vote is in June."), Passage("p8:0", 8, "Appendix.")]
        self.usage = {"input_tokens": 80, "output_tokens": 7, "inference_time_ms": 12}

    def test_valid_joint_response_resolves_verbatim_evidence_in_one_call(self):
        for label in (0, 1, 2):
            with self.subTest(label=label):
                ids = [] if label == 1 else ["p3:0"]
                self.model.get_response.reset_mock()
                self.model.get_response.return_value = (json.dumps({"label": label, "passage_ids": ids}), self.usage)
                verdict, evidence, metrics = self.classifier.classify_booklet_joint(self.passages, "Claim", "Proposal")
                self.assertEqual((verdict, metrics), (label, self.usage))
                self.assertEqual(evidence, [] if not ids else [{"page": 3, "text": "The vote is in June."}])
                self.model.get_response.assert_called_once()
                prompt = self.model.get_response.call_args.args[0]
                self.assertEqual(prompt.count(self.passages[0].text), 1)
                self.assertIn('"vote": "Proposal"', prompt)

    def test_invalid_answers_get_one_repair_and_count_both_calls(self):
        invalid = [
            "invalid", "null", '{"label":true,"passage_ids":[]}', '{"label":1,"passage_ids":["p3:0"]}',
            '{"label":0,"passage_ids":[]}', '{"label":2,"passage_ids":["p9:0"]}',
            '{"label":0,"passage_ids":["p3:0","p3:0"]}', '{"label":0,"passage_ids":[{}]}',
        ]
        for first in invalid:
            with self.subTest(first=first):
                self.model.get_response.side_effect = [
                    (first, self.usage), ('```json\n{"label":1,"passage_ids":[]}\n```', self.usage),
                ]
                label, quotes, metrics = self.classifier.classify_booklet_joint(self.passages, "Claim")
                self.assertEqual((label, quotes), (1, []))
                self.assertEqual(metrics, {key: value * 2 for key, value in self.usage.items()})

    def test_second_invalid_response_fails(self):
        self.model.get_response.return_value = ('{"label":2,"passage_ids":"p3:0"}', self.usage)
        with self.assertRaisesRegex(ValueError, "after two attempts"):
            self.classifier.classify_booklet_joint(self.passages, "Claim")
        self.assertEqual(self.model.get_response.call_count, 2)
