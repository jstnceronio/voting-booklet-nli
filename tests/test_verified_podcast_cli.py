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
from voting_nli.dialogue.audio import SAMPLE_RATE


class VerifiedPodcastCLITest(unittest.TestCase):
    def test_revision_recheck_audio_and_resume(self):
        old = "La date est en mai. " * 6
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
                claim = corrected if stage.endswith("1") else old
                data = {"turns": [
                    {"id": turn["id"], "claims": [claim.strip()] if i == 0 else [], "reason": "Question"}
                    for i, turn in enumerate(turns)
                ]}
            else:
                self.assertEqual(stage, "revision 1")
                self.assertIn("Return French replacement", prompt)
                data = {"replacements": [{"id": "t001", "text": corrected, "passage_ids": ["p1:0"]}]}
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
                classifier.return_value.classify_with_evidence.side_effect = [
                    (1, [], {}), (0, [{"page": 1, "text": corrected.strip()}], {}),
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
                with wave.open(result["audio"]["path"]) as recording:
                    duration = recording.getnframes() / recording.getframerate()
                self.assertEqual(duration, result["audio"]["duration_seconds"])
                self.assertTrue(480 <= duration <= 720)
                speak.reset_mock()
                main([*args, "--resume"])
                speak.assert_not_called()
