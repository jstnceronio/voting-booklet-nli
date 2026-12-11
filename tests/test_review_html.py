from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from voting_nli.dialogue.review import _write_review


class ReviewHtmlTest(unittest.TestCase):
    def test_full_report_handles_all_verdicts_and_escapes_source_text(self):
        texts = [
            "Confirmed <script> & original.",
            "Neutral & disputed <tag>.",
            "Pending claim.",
            "Unreviewed <turn>.",
            "A question?",
        ]
        turns = [
            {"id": f"t{index:03d}", "speaker": "host" if index % 2 else "explainer", "text": text}
            for index, text in enumerate(texts, 1)
        ]
        review = {
            "status": "partial",
            "errors": [{"section": "Extraction <section>", "error_type": "Error & retry"}],
            "rounds": [{
                "claims": [
                    {"turn_id": "t001", "text": texts[0], "label": 0},
                    {"turn_id": "t002", "text": "Neutral & disputed", "label": 1},
                    {"turn_id": "t002", "text": "disputed <tag>", "label": 2,
                     "evidence": [{"page": 4, "text": "Evidence <quote> & context."}]},
                    {"turn_id": "t003", "text": "Pending claim"},
                ],
                "non_factual_turns": [{"turn_id": "t005", "reason": "Question"}],
            }],
        }
        languages = [
            ("de", "Podcast-Prüfbericht", "Unvollständig", "Nicht ausreichend belegt", "Widersprochen", "Nicht geprüft"),
            ("fr", "Rapport de vérification du podcast", "Incomplet", "Non étayé", "Contredit", "Non vérifié"),
            ("it", "Rapporto di verifica del podcast", "Incompleta", "Non corroborato", "Contraddetto", "Non verificato"),
            ("en", "Podcast fact-check", "Incomplete", "Unsupported", "Contradicted", "Unchecked"),
        ]
        with TemporaryDirectory() as directory:
            for language, title, status, neutral, contradiction, unchecked in languages:
                with self.subTest(language=language):
                    script = {
                        "language": language, "vote": "Proposal <name> & scope", "turns": turns,
                        "sections": [{"title": "Discussion <one>", "turn_ids": [turn["id"] for turn in turns]}],
                    }
                    path = Path(directory) / f"review-{language}.html"
                    _write_review(path, script, review)
                    report = path.read_text(encoding="utf-8")

                    self.assertIn(f'<html lang="{language}">', report)
                    self.assertIn(f"<title>{title}</title>", report)
                    self.assertIn(f"<strong>{status}</strong>", report)
                    self.assertIn('href="podcast.wav"', report)
                    self.assertIn('href="final-script.md"', report)
                    self.assertIn("<h1>Proposal &lt;name&gt; &amp; scope</h1>", report)
                    self.assertIn("<h2>Discussion &lt;one&gt;</h2>", report)
                    self.assertIn("<p>Confirmed &lt;script&gt; &amp; original.</p>", report)
                    self.assertIn(
                        f'<mark class="unsupported" title="{neutral}">Neutral &amp; </mark>'
                        f'<mark class="contradicted" title="{contradiction}">disputed</mark>'
                        f'<mark class="contradicted" title="{contradiction}"> &lt;tag&gt;</mark>',
                        report,
                    )
                    self.assertIn(f'<mark class="unchecked" title="{unchecked}">Pending claim</mark>', report)
                    self.assertIn(f'<mark class="unchecked" title="{unchecked}">Unreviewed &lt;turn&gt;.</mark>', report)
                    self.assertIn("Evidence &lt;quote&gt; &amp; context.</blockquote>", report)
                    self.assertIn("Extraction &lt;section&gt; (Error &amp; retry)", report)
                    self.assertIn("<p>A question?</p>", report)
                    for tag in ("script", "name", "one", "tag", "quote", "turn", "section"):
                        self.assertNotIn(f"<{tag}>", report)
