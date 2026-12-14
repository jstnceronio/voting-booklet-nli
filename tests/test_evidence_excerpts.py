"""Regression coverage for booklet evidence excerpts."""

import unittest
from unittest.mock import Mock

from voting_nli.cases import Passage
from voting_nli.nli import Classifier
from voting_nli.nli.scoped import printed_proposal_pages


class EvidenceExcerptTest(unittest.TestCase):
    def test_printed_scope_uses_title_and_stops_at_the_next_proposal(self):
        passages = [
            Passage("p4:0", 4, "4 Primo oggetto: Finanze\n\nIn breve Legge sulle finanze\n\nTesto"),
            Passage("p5:0", 5, "Raccomandazione"),
            Passage("p6:0", 6, "6 Secondo oggetto: Trasporti\n\nIn breve Legge sui trasporti\n\nTesto"),
            Passage("p8:0", 8, "8 Primo oggetto: Finanze\n\nIn dettaglio Legge sulle finanze\n\nTesto"),
            Passage("p9:0", 9, "Articolo"),
            Passage("p10:0", 10, "10 Secondo oggetto: Trasporti\n\nIn dettaglio Legge sui trasporti"),
        ]
        self.assertEqual(printed_proposal_pages(passages, "Legge sulle finanze"), {4, 5, 8, 9})
        self.assertEqual(printed_proposal_pages(passages, "Finanze"), {4, 5, 8, 9})
        self.assertEqual(printed_proposal_pages(passages, "Proposta finanze"), set())

    def test_vote_cover_cannot_be_cited_for_a_recommendation(self):
        cover = Passage(
            "p1:0", 1, "Volksabstimmung\n14. Juni 2026\n\nErste Vorlage: Nachhaltigkeitsinitiative",
        )
        recommendation = Passage(
            "p5:0", 5, "Bundesrat und Parlament empfehlen, die Nachhaltigkeitsinitiative abzulehnen.",
        )
        pages = [cover, recommendation]
        claim = "Der Bundesrat lehnt die Initiative ab"
        usage = {"input_tokens": 10, "output_tokens": 2, "inference_time_ms": 1}
        for joint in (False, True):
            with self.subTest(joint=joint):
                def cite(passage):
                    if joint:
                        return f'{{"label":0,"passage_ids":["{passage.id}"]}}', usage
                    return f'["{passage.id}"]', usage

                model = Mock()
                model.get_response.side_effect = [cite(cover), cite(recommendation)]
                classifier = Classifier(model, joint_booklet=joint)
                if joint:
                    _, evidence, _ = classifier.classify_booklet_joint(pages, claim)
                else:
                    evidence, _ = classifier.select_evidence(pages, claim, 0)
                self.assertEqual(evidence, [{"page": 5, "text": recommendation.text}])
                self.assertNotIn("Volksabstimmung", model.get_response.call_args_list[0].args[0])

        model = Mock()
        model.get_response.return_value = ('["p1:0"]', usage)
        evidence, _ = Classifier(model).select_evidence(pages, "Die Abstimmung findet am 14. Juni 2026 statt.", 0)
        self.assertEqual(evidence[0]["page"], 1)

    def test_scoped_ranking_can_use_the_third_excerpt(self):
        evidence = [
            {"page": page, "text": text}
            for page, text in enumerate(("Original.", "Second.", "Third.", "Fourth."), start=1)
        ]
        decisive = "Les autorités acceptent obligatoirement le nouveau justificatif numérique."
        selected = [
            (Passage("p5:0", 5, "Il est proposé de modifier les conditions."), "Il est proposé de modifier les conditions."),
            (Passage("p6:0", 6, "Le système est financé à long terme."), "Le système est financé à long terme."),
            (Passage("p7:0", 7, decisive), decisive),
        ]
        result = Classifier._rank_scoped_evidence(evidence, selected, decisive)
        self.assertEqual(result, evidence + [{"page": 7, "text": decisive}])

    def test_booklet_fills_one_spare_slot_with_a_nearby_verbatim_excerpt(self):
        claim = "Das Parlament beziffert den zusätzlichen Finanzbedarf auf jährlich zwei Millionen Franken."
        excerpt = "Das Parlament beziffert den zusätzlichen Finanzbedarf auf jährlich drei Millionen Franken."
        pages = [
            Passage("p2:0", 2, "Die Vorlage führt zu jährlichen Mehrkosten."),
            Passage("p4:0", 4, "Finanzielle Folgen\n\n" + excerpt),
            Passage("p8:0", 8, "Andere Vorlage\n\n" + claim),
        ]
        model = Mock()
        model.get_response.return_value = ('["p2:0"]', {})
        evidence, _ = Classifier(model).select_evidence(pages, claim, 2)
        self.assertEqual(evidence, [
            {"page": 2, "text": pages[0].text},
            {"page": 4, "text": excerpt},
        ])
        model.get_response.assert_called_once()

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

    def test_cross_language_summary_claim_can_match_the_cited_source_wording(self):
        title = "Iniziativa Servizio civico"
        sentence = (
            "L’introduzione di un obbligo generale di prestare servizio comporterebbe "
            "il raddoppio delle persone reclutate rispetto a oggi."
        )
        summary = Passage("p4:0", 4, f"4\n\nIn breve {title}\n\n{sentence}")
        detail = Passage("p11:0", 11, "In dettaglio. " + sentence)
        model = Mock()
        model.get_response.return_value = ('["p11:0"]', {})
        evidence, _ = Classifier(model).select_evidence(
            [summary, detail], "Die Zusammenfassung sagt, dass sich die Zahl der Rekruten halbieren würde.",
            2, title,
        )
        self.assertEqual(evidence[-1], {"page": 4, "text": sentence})
        model.get_response.assert_called_once()

    def test_dialogue_repairs_only_the_malformed_verification_step(self):
        model = Mock()
        replies = [None, "0", '["unknown"]', "bad", '["p2:0"]', "0 or 2", "0"]
        model.get_response.side_effect = [(reply, {"input_tokens": 1}) for reply in replies]
        result = Classifier(model).classify_with_evidence(
            "Booklet", "Claim", passages=[Passage("p2:0", 2, "Source.")], claim_context="Dialogue",
        )
        self.assertEqual(result, (0, [{"page": 2, "text": "Source."}], {"input_tokens": len(replies)}))

    def test_dialogue_never_accepts_an_ambiguous_verdict(self):
        model = Mock()
        model.get_response.return_value = ("0 or 2", {})
        with self.assertRaisesRegex(ValueError, "Invalid NLI response"):
            Classifier(model).classify("Booklet", "Claim", claim_context="Dialogue")
        self.assertEqual(model.get_response.call_count, 3)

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
