import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier, Event
import unittest
from unittest.mock import Mock, patch

from voting_nli.cases import Booklet
from voting_nli.dialogue.review import REVIEW_LABELS, _highlight, review_podcast


class ParallelReviewTest(unittest.TestCase):
    def test_report_highlights_a_neutral_claim_with_its_localized_label(self):
        self.assertEqual(
            _highlight("Claim.", [{"text": "Claim.", "label": 1}], REVIEW_LABELS["fr"]),
            '<mark class="unsupported" title="Non étayé">Claim.</mark>',
        )

    def test_extraction_overlaps_and_resumes_only_the_failed_section(self):
        turns = [
            {"id": f"t{number:03d}", "speaker": "host", "text": f"Claim {number}."}
            for number in range(1, 4)
        ]
        script = {
            "source": {}, "vote": "Proposal", "turns": turns,
            "sections": [{"title": turn["text"], "turn_ids": [turn["id"]]} for turn in turns],
        }
        workers = Barrier(3, timeout=5)
        third_ready = Event()

        def extract(prompt, *, stage):
            index = int(stage.rsplit(" ", 1)[-1]) - 1
            if first_run:
                workers.wait()
                if index == 2:
                    third_ready.set()
                if index == 0 and not third_ready.wait(5):
                    raise TimeoutError("Third worker did not start")
                if index == 1:
                    raise TimeoutError("Service unavailable")
            turn = turns[index]
            return json.dumps({"turns": [{"id": turn["id"], "claims": [turn["text"]]}]}), {}

        model = Mock()
        model.get_response.side_effect = extract
        booklet = Booklet("Source", [])
        first_run = True
        with TemporaryDirectory() as directory, patch("voting_nli.dialogue.review._verify_round") as verify:
            root = Path(directory)
            script_path = root / "draft.json"
            script_path.write_text(json.dumps(script))
            self.assertEqual(review_podcast(script, script_path, booklet, model, root), "partial")
            saved = json.loads((root / "review.json").read_text())
            self.assertEqual(saved["extracted_sections"], [0, 2])
            self.assertEqual(
                [(claim["id"], claim["turn_id"]) for claim in saved["rounds"][0]["claims"]],
                [("c001", "t001"), ("c002", "t003")],
            )
            self.assertEqual(verify.call_args.kwargs["max_workers"], 8)

            first_run = False
            model.get_response.reset_mock()
            self.assertEqual(review_podcast(script, script_path, booklet, model, root), "complete")
            model.get_response.assert_called_once()
            self.assertEqual(model.get_response.call_args.kwargs["stage"], "post-recording extraction 2")
