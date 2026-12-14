import io
import json
import os
import tempfile
import unittest
import wave
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import pymupdf

from voting_nli.cli import main
from voting_nli.cases import Passage
from voting_nli.dialogue.audio import SAMPLE_RATE
from voting_nli.dialogue.workflow import _revision_sources, _validate_revision


class VerifiedPodcastCLITest(unittest.TestCase):
    def test_final_revision_requires_source_or_deletion(self):
        original = "Die Grenze liegt bei 9 Millionen. Das gilt vor 2050."
        turns = [
            {"id": f"t{i:03d}", "speaker": "host" if i % 2 else "explainer",
             "text": original if i == 2 else "Weitere Fragen zur Vorlage. " * 8}
            for i in range(1, 5)
        ]
        passage = Passage("p11:0", 11, "Die Gren\xad\n  ze liegt bei 9,5\n Millionen.")
        correction = "Die Grenze liegt bei 9,5 Millionen."
        claim = {"turn_id": "t002", "text": original, "quote": original, "label": 1}
        choices = _revision_sources([claim], [passage], "Vorlage")
        entry = {"id": "t002", "source_id": "unknown"}

        def revise():
            return _validate_revision({"replacements": [entry]}, turns, [claim], choices, mode="section")

        with self.assertRaises(ValueError):
            revise()
        entry["source_id"] = "s1"
        revised, sources = revise()
        self.assertEqual(revised[1]["text"], correction)
        self.assertEqual(sources[0]["source_quote"], correction)
        self.assertEqual(sources[0]["passage_ids"], [passage.id])
        self.assertEqual(sources[0]["page"], 11)
        entry.update(source_id=None, text=correction)
        with self.assertRaises(ValueError):
            revise()
        entry["text"] = "Das gilt vor 2050."
        self.assertEqual(revise()[0][1]["text"], entry["text"])

    def test_revision_recheck_audio_and_resume(self):
        old = "La date est en mai. " * 6
        intermediate = "La date est en juillet. " * 6
        corrected = "La date est en juin. " * 6
        turns = [
            {"id": f"t{i:03d}", "speaker": "host" if i % 2 else "explainer", "text": old if i == 1 else "Voulez-vous en parler davantage ? " * 6}
            for i in range(1, 5)
        ]

        def respond(prompt, *, stage):
            if stage == "draft":
                self.assertIn("Write all spoken text in French", prompt)
                data = {"turns": turns}
            elif stage.startswith("extraction"):
                claim = [old, intermediate, corrected][int(stage[-1])]
                data = {"turns": [
                    {"id": turn["id"], "claims": [claim.strip()] if i == 0 else [], "reason": "Question"}
                    for i, turn in enumerate(turns)
                ]}
            else:
                self.assertIn("Return French replacement", prompt)
                entry = {"id": "t001", "text": intermediate, "source_id": "s1"}
                if stage == "revision 2":
                    self.assertIn("source_id", prompt)
                    entry.update(text=corrected)
                data = {"replacements": [entry]}
            return json.dumps(data), {}

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pdf = root / "booklet.pdf"
            with pymupdf.open() as document:
                document.new_page().insert_text((72, 72), corrected.strip())
                document.save(pdf)
            directory = root / "run"
            args = ["podcast", "--pdf", str(pdf), "--vote", "Proposition", "--language", "fr",
                    "--output-dir", str(directory)]
            with (
                patch.dict(os.environ, API_KEY="test", BASE_URL="https://example.invalid", LLMHUB_API_KEY="test", MODEL="test"),
                patch("voting_nli.dialogue.workflow.Model") as model,
                patch("voting_nli.dialogue.workflow.Classifier") as classifier,
                patch("voting_nli.dialogue.audio._speech_frames") as speak,
                redirect_stderr(io.StringIO()), redirect_stdout(io.StringIO()) as stdout,
            ):
                model.return_value.settings.model = "test"
                model.return_value.get_response.side_effect = respond
                blocked = root / "blocked"
                classifier.return_value.classify_with_evidence.return_value = (1, [], {})
                with self.assertRaises(SystemExit):
                    main([*args[:-1], str(blocked)])
                speak.assert_not_called()
                self.assertEqual(json.loads((blocked / "verification.json").read_text())["status"], "needs_review")
                self.assertTrue(json.loads((blocked / "pipeline.json").read_text())["needs_review"])
                self.assertFalse((blocked / "podcast.wav").exists())
                classifier.return_value.classify_with_evidence.side_effect = [
                    (1, [], {}), (2, [], {}), (0, [{"page": 1, "text": corrected.strip()}], {}),
                ] * 10
                speak.side_effect = TimeoutError("speech interrupted")
                with self.assertRaises(SystemExit):
                    main(args)
                self.assertFalse((directory / "podcast.wav").exists())
                log = json.loads((directory / "verification.json").read_text())
                self.assertEqual(log["status"], "verified")
                self.assertTrue(all(c["text"] == corrected.strip() for c in log["rounds"][-1]["claims"]))
                self.assertIn(corrected.strip(), (directory / "final-script.md").read_text())
                model.return_value.get_response.side_effect = AssertionError("unexpected regeneration")
                speak.side_effect = None
                speak.return_value = b"\x01\x00" * (12 * SAMPLE_RATE)
                main([*args, "--resume"])
                result = json.loads(stdout.getvalue())
                self.assertEqual(result["review_status"], "complete")
                review = json.loads((directory / "review.json").read_text())
                self.assertEqual(review["rounds"], log["rounds"])
                self.assertTrue(review["verified_before_audio"])
                html = (directory / "review.html").read_text()
                self.assertIn("Page 1", html)
                self.assertNotIn(old.strip(), html)
                with wave.open(result["audio"]["path"]) as recording:
                    duration = recording.getnframes() / recording.getframerate()
                self.assertEqual(duration, result["audio"]["duration_seconds"])
                self.assertTrue(480 <= duration <= 720)
                speak.reset_mock()
                main([*args, "--resume"])
                speak.assert_not_called()
