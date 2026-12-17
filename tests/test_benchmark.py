"""Benchmark entry point with real booklet parsing and a mocked Apertus model."""

from contextlib import chdir, redirect_stderr, redirect_stdout
from importlib.util import find_spec
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import pymupdf

from voting_nli.cases import Passage
from voting_nli.cli import main as predict
from voting_nli.evaluation import prepare_cases
from voting_nli.evaluation.run_benchmark import main


METRICS = {"input_tokens": 100, "output_tokens": 2, "inference_time_ms": 5}


def _write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


@unittest.skipUnless(find_spec("rapidfuzz") and find_spec("sklearn"), "benchmark evaluator dependencies required")
class BenchmarkTest(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        booklets = root / "pdfs"
        booklets.mkdir()
        with pymupdf.open() as document:
            for _ in range(3):
                document.new_page()
            document.new_page().insert_text((72, 72), "The vote is in June.")
            document.set_toc([[1, "Proposal", 4]])
            document.save(booklets / "vote.pdf")
        self.cases = root / "cases.jsonl"
        self.expected = root / "expected-labels.jsonl"
        self.output = root / "run"
        self.rows = [
            {"id": "booklet", "vote": "Proposal", "booklet": {"path": "booklets/vote.pdf"},
             "claim": {"text": "The vote is in June."}},
            {"id": "reference", "reference": {"text": "Source."}, "claim": {"text": "Unrelated claim."}},
        ]
        _write_jsonl(self.cases, self.rows)
        _write_jsonl(self.expected, [
            {"id": "booklet", "label": 0, "reference": "The vote is in June."},
            {"id": "reference", "label": 1},
        ])
        self.flags = [
            "--cases", str(self.cases), "--expected", str(self.expected),
            "--booklets-dir", str(booklets), "--output-dir", str(self.output), "--workers", "1",
        ]
        self.model = self.enterContext(patch("voting_nli.evaluation.run_benchmark.Model"))
        self.model.return_value.settings = SimpleNamespace(model="test", base_url="https://example.invalid/v1")
        self.answer = self.model.return_value.get_response
        self.errors = self.enterContext(redirect_stderr(io.StringIO()))
        self.enterContext(redirect_stdout(io.StringIO()))

    def test_proposal_first_isolated_from_default_and_task_b(self):
        self.answer.side_effect = [
            ('{"label":0,"citations":[1]}', METRICS), ("0", METRICS), ("1", METRICS),
        ]
        main([*self.flags, "--booklet-mode", "proposal-first"])
        rows = [json.loads(line) for line in (self.output / "predictions.jsonl").read_text().splitlines()]
        self.assertEqual([r["label"] for r in rows], [0, 1])
        self.assertEqual(rows[0]["evidence"][0]["page"], 4)
        self.assertEqual(rows[0]["metrics"]["input_tokens"], 200)
        traces = json.loads((self.output / "proposal-traces.json").read_text())
        self.assertEqual(list(traces), ["booklet"])
        self.assertFalse(traces["booklet"]["fallback"])
        self.assertNotIn("_proposal_trace", rows[0])
        with self.assertRaises(SystemExit):
            main([*self.flags, "--resume"])
        self.assertIn("Resume requires", self.errors.getvalue())

    def test_prepared_defaults_feed_both_tasks_and_resume(self):
        row = {
            "booklet_publish_date": "2026-06-14", "booklet_url": "https://example.invalid/vote.pdf",
            "reference_language": "de", "reference_string": "The vote is in June.",
            "claim_language": "fr", "claim": "The vote is in June.", "vote": "Proposal", "entailment_label": 0,
        }
        self.enterContext(chdir(self.cases.parent))
        with (
            patch.object(prepare_cases, "download", side_effect=[
                json.dumps(row).encode(), Path("pdfs/vote.pdf").read_bytes(),
            ]),
            patch("sys.argv", ["prepare_cases.py", "--download-booklets"]),
        ):
            prepare_cases.main()

        self.answer.side_effect = [
            ("1", METRICS), ('{"label":0,"citations":[1]}', METRICS), ("0", METRICS), ("0", METRICS),
        ]
        flags = ["--output-dir", str(self.output), "--workers", "1"]
        main(flags)
        scores = json.loads((self.output / "scores.json").read_text())
        self.assertEqual(scores["responses"], 2)
        self.assertEqual(scores["tasks"]["A"]["evidence_score"], 1.0)
        self.assertEqual(scores["tasks"]["B"]["macro_f1"], 1.0)
        self.answer.reset_mock()
        main([*flags, "--resume"])
        self.answer.assert_not_called()

    def test_mixed_prediction_cli_needs_no_gold_and_g_is_opt_in(self):
        self.expected.unlink()
        (self.cases.parent / "pdfs").rename(self.cases.parent / "booklets")
        for options, expected in [([], 2), (["--classification-variant", "G"], 1)]:
            with self.subTest(options=options), patch("voting_nli.nli.cli.Model") as model:
                # Only the default classifier verifies the proposed contradiction.
                replies = ["1", '{"label":2,"citations":[1]}']
                if not options:
                    replies.append("2")
                replies.append("1")
                model.return_value.get_response.side_effect = [(reply, METRICS) for reply in replies]
                predict(["--input", str(self.cases), "--output", str(self.output), *options])
                rows = [json.loads(line) for line in self.output.read_text().splitlines()]
                self.assertEqual([(r["id"], r["label"]) for r in rows], [("booklet", expected), ("reference", 1)])

    def test_variant_review_is_independent_of_citation_augmentation_and_resume(self):
        self.answer.side_effect = [
            ("2", METRICS), ('["p4:0"]', METRICS), ('{"label":1,"citations":[]}', METRICS),
            ("2", METRICS), ("1", METRICS),
        ]
        with patch("voting_nli.evaluation.run_benchmark.LocalEvidenceRetriever") as retriever:
            retriever.return_value.retrieve.return_value = [Passage("extra", 4, "More context.")]
            main([*self.flags, "--classification-variant", "E"])
            retriever.return_value.retrieve.assert_called_once()
            self.assertIn("More context.", self.answer.call_args_list[3].args[0])
            self.assertEqual(self.answer.call_count, 5)
            self.assertFalse((self.output / "rag-candidates.jsonl").exists())
            for options in ([], ["--classification-variant", "E", "--evidence-rag"]):
                with self.assertRaises(SystemExit):
                    main([*self.flags, "--resume", *options])
            self.assertEqual(self.answer.call_count, 5)

    def test_scoped_verdict_and_missing_task_b_prediction(self):
        self.answer.side_effect = [
            ("1", METRICS), ('{"label":0,"citations":[1]}', METRICS),
            ("0", METRICS), ("invalid label", METRICS),
        ]
        main(self.flags)
        self.assertEqual(
            [call.kwargs["stage"] for call in self.answer.call_args_list],
            ["NLI classification", "proposal evidence and verdict", "scoped evidence verification", "NLI classification"],
        )
        prediction = json.loads((self.output / "predictions.jsonl").read_text())
        self.assertEqual(prediction["label"], 0)
        self.assertEqual(prediction["evidence"][0]["page"], 4)
        scores = json.loads((self.output / "scores.json").read_text())
        self.assertEqual(scores["tasks"]["A"]["evidence_score"], 1.0)
        self.assertEqual(scores["tasks"]["B"]["missing_predictions"], 1)
        self.assertEqual(json.loads((self.output / "failures.jsonl").read_text())["id"], "reference")

    def test_resume_after_interruption_skips_saved_prediction(self):
        self.answer.side_effect = [
            ("1", METRICS), ('{"label":1,"citations":[]}', METRICS), KeyboardInterrupt(),
        ]
        with self.assertRaises(SystemExit) as raised:
            main(self.flags)
        self.assertEqual(raised.exception.code, 130)
        self.assertEqual(len(list((self.output / "checkpoints").glob("*.json"))), 1)
        self.assertFalse((self.output / "scores.json").exists())

        self.answer.reset_mock()
        self.answer.side_effect = [("1", METRICS)]
        main([*self.flags, "--resume"])
        self.answer.assert_called_once()
        rows = (self.output / "predictions.jsonl").read_text().splitlines()
        self.assertEqual([json.loads(row)["id"] for row in rows], ["booklet", "reference"])

    def test_preflight_rejects_duplicate_case_ids(self):
        _write_jsonl(self.cases, [*self.rows, self.rows[0]])
        with self.assertRaises(SystemExit) as raised:
            main(self.flags)
        self.assertEqual(raised.exception.code, 1)
        self.assertIn("duplicate ID", self.errors.getvalue())
        self.assertFalse(self.output.exists())
        self.model.assert_not_called()

    def test_rag_replay_keeps_missing_ids_and_does_not_repeat_classification(self):
        baseline = self.cases.parent / "baseline.jsonl"
        _write_jsonl(baseline, [{
            "id": "booklet", "label": 0, "label_name": "entailment",
            "evidence": [{"page": 1, "text": "An earlier, unrelated quotation."}],
            "metrics": METRICS,
        }])
        with patch("voting_nli.evaluation.run_benchmark.LocalEvidenceRetriever") as retriever:
            retriever.return_value.retrieve.return_value = [Passage("p4:0/0-20", 4, "The vote is in June.")]
            self.answer.return_value = '{"id":"p4:0/0-20"}', METRICS
            main([*self.flags, "--evidence-rag", "--baseline-predictions", str(baseline)])
        self.assertEqual([call.kwargs["stage"] for call in self.answer.call_args_list], ["retrieved evidence selection"])
        report = json.loads((self.output / "rag-comparison.json").read_text())
        self.assertEqual(report["changes"], {"gained": ["booklet"], "lost": []})
        self.assertEqual(report["recall_at_20"], {"hits": 1, "cases": 1, "score": 1.0})
        prediction = json.loads((self.output / "predictions.jsonl").read_text())
        self.assertEqual((prediction["id"], prediction["label"]), ("booklet", 0))
        self.assertNotIn("_rag_trace", prediction)
        scores = json.loads((self.output / "scores.json").read_text())
        self.assertEqual(scores["tasks"]["B"]["missing_predictions"], 1)

    def test_web_mode_scores_retrieved_evidence_and_measures_failed_attempts(self):
        with patch("voting_nli.evaluation.run_benchmark.LocalEvidenceRetriever") as retriever:
            retriever.return_value.retrieve.return_value = [Passage("p4:0/0-20", 4, "The vote is in June.")]
            self.answer.side_effect = [('{"label":0,"passage_ids":["p4:0/0-20"]}', METRICS), ("invalid", METRICS)]
            main([*self.flags, "--web-mode", "retrieval-first"])
        self.assertEqual([call.kwargs["stage"] for call in self.answer.call_args_list],
                         ["retrieval-first NLI", "NLI classification"])
        limits = self.model.call_args.kwargs
        self.assertEqual(limits["timeout_seconds"], 60)
        self.assertEqual(limits["max_retries"], 0)
        scores = json.loads((self.output / "scores.json").read_text())
        timings = json.loads((self.output / "latency.json").read_text())
        prediction = json.loads((self.output / "predictions.jsonl").read_text())
        self.assertEqual(scores["tasks"]["A"]["evidence_score"], 1.0)
        self.assertEqual(timings["all_cases"]["count"], 2)
        self.assertEqual(timings["successful_cases"]["count"], 1)
        self.assertEqual(timings["cases"]["reference"]["status"], "failed")
        self.assertNotIn("_wall_ms", prediction)

    def test_web_mode_scoped_rag_records_the_extended_browser_limits(self):
        self.answer.side_effect = [
            ("1", METRICS), ('{"label":1,"citations":[]}', METRICS), ("1", METRICS),
        ]
        with patch("voting_nli.evaluation.run_benchmark.LocalEvidenceRetriever"):
            main([*self.flags, "--web-mode", "scoped", "--evidence-rag"])
        settings = json.loads((self.output / "benchmark.json").read_text())
        self.assertEqual(settings["browser_limits"], {"claim_seconds": 180, "request_seconds": 120})
        requests = [call.kwargs for call in self.model.call_args_list if call.kwargs]
        self.assertEqual([(request["timeout_seconds"], request["max_retries"]) for request in requests],
                         [(120, 0), (120, 0)])
