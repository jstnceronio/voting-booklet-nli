import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from voting_nli.cases import Booklet
from voting_nli.dialogue.pipeline import create_podcast


class PodcastLanguageTest(unittest.TestCase):
    def test_draft_prompt_and_checkpoint_use_the_selected_language(self):
        for language, name in (("de", "German"), ("fr", "French"), ("it", "Italian"), ("en", "English")):
            with self.subTest(language=language), TemporaryDirectory() as tmp:
                pdf = Path(tmp) / "source.pdf"
                pdf.write_bytes(b"fixture")
                output = Path(tmp) / "podcast"
                with (
                    patch("voting_nli.dialogue.podcast.Settings", return_value=SimpleNamespace(model="test")),
                    patch("voting_nli.dialogue.pipeline.SpeechSettings", return_value=SimpleNamespace(base_url="test")),
                    patch("voting_nli.dialogue.workflow.read_booklet", return_value=Booklet("Selected source", [])),
                    patch("voting_nli.dialogue.workflow.Model") as model,
                ):
                    model.return_value.settings.model = "test"
                    model.return_value.get_response.side_effect = TimeoutError("stop after inspecting the draft prompt")
                    with self.assertRaises(TimeoutError):
                        create_podcast(pdf, "Proposal", output, language=language)
                    prompt = model.return_value.get_response.call_args.args[0]
                    self.assertIn(f"Write all spoken text in {name}", prompt)
                    self.assertIn(f"Target 140 {name} spoken words", prompt)
                    self.assertIn("Selected source", prompt)
                    self.assertEqual(json.loads((output / "pipeline.json").read_text())["language"], language)
                    with self.assertRaisesRegex(ValueError, "same PDF, proposal, language"):
                        create_podcast(pdf, "Proposal", output, resume=True,
                                       language="en" if language == "de" else "de")
