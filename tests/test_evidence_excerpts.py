"""Regression coverage for booklet evidence excerpts."""

import unittest
from unittest.mock import Mock

from voting_nli.cases import Passage
from voting_nli.nli import Classifier


class EvidenceExcerptTest(unittest.TestCase):
    def test_dialogue_rechecks_citations_after_salvaging_evidence_selection(self):
        passages = [Passage(f"p{page}:0", page, f"Source {page}.") for page in range(1, 7)]
        metrics = {"input_tokens": 1, "output_tokens": 1, "inference_time_ms": 1}
        response = '["p70:0", "p1:0", "p1:0", "p2:0", "p3:0", "p4:0", "p5:0", "p6:0"]'
        for grounded_label, expected in (("2", 2), ("0", 1)):
            with self.subTest(grounded_label=grounded_label):
                model = Mock()
                model.get_response.side_effect = [
                    ("2", metrics), (response, metrics), (response, metrics), (grounded_label, metrics),
                ]
                label, evidence, _ = Classifier(model, joint_booklet=True).classify_with_evidence(
                    "Booklet", "Claim", passages=passages, claim_context="Dialogue",
                )
                self.assertEqual(label, expected)
                self.assertEqual([item["page"] for item in evidence], list(range(1, 6)) if expected == 2 else [])

    def test_summary_claim_gets_verbatim_paragraph_only_for_its_proposal(self):
        text = (
            "Le projet prévoit un congé de paternité de deux semaines à prendre dans les "
            "six mois suivant la naissance de l’enfant."
        )
        claim = "Le résumé précise que le congé de paternité dure quatre semaines."
        pages = [
            Passage("p4:0", 4, f"4\n\nEn bref Congé de paternité prolongé\n\n{text}"),
            Passage("p6:0", 6, f"6\n\nEn bref Congé de paternité\n\n{text}"),
            Passage("p15:0", 15, "Im Detail. " + text),
        ]
        classifier = Classifier(Mock())
        classifier.model.get_response.return_value = ('["p15:0"]', {})
        baseline = [{"page": 15, "text": pages[2].text}, {"page": 15, "text": text}]
        for vote, wording, extra in (
            ("Congé de paternité", claim, [{"page": 6, "text": text}]),
            ("Congé", claim, []),
            (None, claim, []),
            ("Congé de paternité", claim.replace("Le résumé", "Le comité"), []),
        ):
            with self.subTest(vote=vote, wording=wording):
                evidence, _ = classifier.select_evidence(pages, wording, 2, vote)
                self.assertEqual(evidence, baseline + extra)
        evidence, _ = classifier.select_evidence(pages, claim, 2, "Congé de paternité", claim_context=claim)
        self.assertEqual(evidence, baseline[:1])

    def test_empty_evidence_yields_neutral_for_either_direction(self):
        passages = [Passage("p2:0", 2, "Source text.")]
        metrics = {"input_tokens": 10, "output_tokens": 2, "inference_time_ms": 5}
        for label, response in (("0", "[]"), ("2", "```json\n[]\n```")):
            with self.subTest(label=label):
                model = Mock()
                model.get_response.side_effect = [(label, metrics), (response, metrics), (response, metrics)]
                result = Classifier(model).classify_with_evidence(
                    "Booklet", "Claim", passages=passages, claim_context="Dialogue",
                )
                self.assertEqual(result, (1, [], {key: value * 2 for key, value in metrics.items()}))
                self.assertEqual(model.get_response.call_count, 2)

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
