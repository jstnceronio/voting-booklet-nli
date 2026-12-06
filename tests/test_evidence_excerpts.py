"""Regression coverage for booklet evidence excerpts."""

import unittest
from unittest.mock import Mock

from voting_nli.cases import Passage
from voting_nli.nli import Classifier


class EvidenceExcerptTest(unittest.TestCase):
    def test_booklet_cites_claim_relevant_verbatim_excerpts_with_page_context(self):
        excerpt = (
            "Der bezahlte Vaterschaftsurlaub dauert zwei Wochen und kann innerhalb "
            "von sechs Monaten nach der Geburt bezogen werden."
        )
        passages = [
            Passage("p2:0", 2, f"Überblick.\n{excerpt}\nWeitere Informationen."),
            Passage("p4:0", 4, "Die Vorlage gilt ab 2027."),
        ]
        metrics = {"input_tokens": 100, "output_tokens": 10, "inference_time_ms": 5}
        model = Mock()
        model.get_response.return_value = ('["p2:0", "p4:0"]', metrics)
        classifier = Classifier(model)
        claim = "Der Vaterschaftsurlaub dauert vier Wochen."
        evidence, actual_metrics = classifier.select_evidence(passages, claim, 2)
        pages = [{"page": passage.page, "text": passage.text} for passage in passages]
        self.assertEqual(evidence, pages + [{"page": 2, "text": excerpt}])
        self.assertEqual(actual_metrics, metrics)
        model.get_response.assert_called_once()
        evidence, _ = classifier.select_evidence(
            passages, claim, 2, claim_context="An attributed dialogue claim.",
        )
        self.assertEqual(evidence, pages)
