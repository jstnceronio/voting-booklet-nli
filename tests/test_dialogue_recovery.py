import unittest
from unittest.mock import Mock

from voting_nli.cases import Passage
from voting_nli.dialogue.workflow import _validate_extraction, _revision_sources, _source_replacement, _validate_revision, _verify_claim
from voting_nli.nli import Classifier


class DialogueRecoveryTest(unittest.TestCase):
    def check_claim(self, responses):
        model = Mock()
        model.get_response.side_effect = [(text, {"input_tokens": 1}) for text in responses]
        passages = [
            Passage("p1:0", 1, "An unrelated proposal."),
            Passage("p2:0", 2, "The population threshold is 9.5 million."),
        ]
        claim = {"passage_ids": [], "text": passages[1].text, "quote": passages[1].text}
        result = _verify_claim(claim, Classifier(model), {p.id: p for p in passages}, "Vote", full_booklet=True)
        self.assertEqual(model.get_response.call_count, len(responses))
        self.assertEqual(result[2]["input_tokens"], len(responses))
        return claim, result

    def test_missing_evidence_requires_new_nli_confirmation(self):
        for retry in ("0", "1", "2"):
            claim, (label, evidence, _) = self.check_claim(["0", "[]", retry])
            self.assertEqual(claim["verification"]["reason"], "missing_evidence")
            self.assertEqual(label, 0 if retry == "0" else 1)
            self.assertEqual([e["page"] for e in evidence], [2] if retry == "0" else [])

    def test_neutral_citation_can_recover_but_conflicting_evidence_blocks(self):
        claim, result = self.check_claim(["0", '["p1:0"]', "1", "0"])
        self.assertEqual(claim["verification"]["reason"], "citation_disagreement")
        self.assertEqual(result[0], 0)
        _, result = self.check_claim(["0", '["p1:0"]', "2"])
        self.assertEqual(result[:2], (1, []))

    def test_neutral_booklet_is_never_overridden_by_word_overlap(self):
        claim, result = self.check_claim(["1"])
        self.assertEqual(claim["verification"]["reason"], "neutral")
        self.assertEqual(result[:2], (1, []))

    def test_correct_only_the_rejected_sentence_and_keep_the_supported_answer(self):
        fact = "Existing agreements must be terminated."
        wrong = "The population threshold is 9 million before 2050."
        correct = "The population threshold is 9.5 million before 2050."
        original = f"{fact} {wrong}"
        claims = [{"turn_id": "t002", "quote": original, "text": text, "label": label}
                  for text, label in [(fact, 0), (wrong, 2)]]
        turns = [{"id": f"t{i:03}", "speaker": "host" if i % 2 else "explainer",
                  "text": original if i == 2 else "Can you explain that further? " * 6}
                 for i in range(1, 5)]
        choices = _revision_sources(claims, [Passage("p11:0", 11, correct)], "Vote")
        entry = _source_replacement(claims, choices)
        data = {"replacements": [entry]}
        revised, sources = _validate_revision(data, turns, claims, choices, mode="section")
        self.assertEqual(revised[1]["text"], f"{fact} {correct}")
        self.assertEqual(sources[0]["source_quote"], correct)
        entry["text"] = correct
        with self.assertRaisesRegex(ValueError, "Retain the supported"):
            _validate_revision(data, turns, claims, choices, mode="section")

    def test_fragment_retrieval_uses_its_turn_without_replacing_a_fragment(self):
        text = "Die Abkommen betreffen den Luftverkehr und die Landwirtschaft."
        claim = {"turn_id": "t002", "quote": text, "text": "die Landwirtschaft", "label": 1}
        choices = _revision_sources([claim], [
            Passage("p1:0", 1, "Die Landwirtschaft."),
            Passage("p2:0", 2, text),
        ], "Vorlage")
        self.assertEqual(choices["t002"]["s1"]["page"], 2)
        self.assertIsNone(_source_replacement([claim], choices))

    def test_recovered_contradiction_still_requires_revision(self):
        _, result = self.check_claim(["2", "[]", "2"])
        self.assertEqual(result[0], 2)
        self.assertEqual(result[1][0]["page"], 2)

    def test_swapped_claim_requires_repair_and_partial_rewrite_checks_entire_answer(self):
        turns = [
            {"id": "t001", "speaker": "host", "text": "What changes?"},
            {"id": "t002", "speaker": "explainer", "text": "Agreements end. The threshold changes in 2050."},
        ]
        question = {"id": "t001", "claims": ["Agreements end."], "reason": "Question"}
        answer = {"id": "t002", "claims": [], "reason": "Question"}
        with self.assertRaisesRegex(ValueError, "belongs to t002"):
            _validate_extraction({"turns": [question, answer]}, turns, {"t002"})
        question["claims"] = []
        for partial in ([], ["Agreements end."]):
            answer["claims"] = partial
            claims, non_factual = _validate_extraction({"turns": [question, answer]}, turns, {"t002"})
            self.assertEqual([c["text"] for c in claims], [turns[1]["text"]])
            self.assertEqual([t["turn_id"] for t in non_factual], ["t001"])
