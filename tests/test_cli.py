"""CLI behavior with real input files and a mocked model."""

from contextlib import redirect_stderr, redirect_stdout
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import pymupdf
from httpx2 import Request
from openai import APIConnectionError

from voting_nli.cli import main
from voting_nli.nli import Classifier
from voting_nli.nli.cli import check_booklet


class CLITest(unittest.TestCase):
    def test_dialogue_handler_receives_generation_resume_and_draft_arguments(self):
        variants = [
            ([], False, None),
            (["--resume"], True, None),
            (["--draft", "edited.json"], False, Path("edited.json")),
        ]
        for flags, resume, draft_path in variants:
            with (
                self.subTest(flags=flags),
                patch("voting_nli.dialogue.cli.generate_dialogue") as generate,
                redirect_stdout(io.StringIO()) as output,
            ):
                generate.return_value = Path("runs/excerpt/verification.json")
                main([
                    "dialogue", "--pdf", "booklet.pdf", "--vote", "Änderung",
                    "--output-dir", "runs/excerpt", *flags,
                ])
                generate.assert_called_once_with(
                    Path("booklet.pdf"), "Änderung", Path("runs/excerpt"),
                    resume=resume, draft_path=draft_path,
                )
                self.assertEqual(json.loads(output.getvalue()), {
                    "verification": "runs/excerpt/verification.json",
                })

    def test_pdf_check_without_batch_arguments(self):
        with tempfile.TemporaryDirectory() as directory:
            pdf = Path(directory) / "booklet.pdf"
            with pymupdf.open() as document:
                document.new_page().insert_text((72, 72), "First page.")
                document.new_page()
                document.new_page().insert_text((72, 72), "Third page.")
                document.save(pdf)
                third_page_text = document[2].get_text(sort=True)

            stdout = io.StringIO()
            metrics = {"input_tokens": 120, "output_tokens": 1, "inference_time_ms": 10}
            with (
                patch("voting_nli.nli.cli.Model") as model,
                redirect_stdout(stdout),
                redirect_stderr(io.StringIO()) as progress,
            ):
                model.return_value.get_response.side_effect = [
                    ("0", metrics), ('```json\n["p3:0"]\n```', metrics),
                ]
                main(["check", "--pdf", str(pdf), "--claim", "Eine Behauptung."])

            self.assertIn("Classifying claim...", progress.getvalue())
            self.assertIn("Selecting evidence (attempt 1/2)...", progress.getvalue())
            self.assertEqual(json.loads(stdout.getvalue()), {
                "label": 0,
                "label_name": "entailment",
                "evidence": [{"page": 3, "text": third_page_text}],
                "metrics": {key: value * 2 for key, value in metrics.items()},
            })
            prompt = model.return_value.get_response.call_args_list[0].args[0]
            data = json.loads(prompt.split("Input:", 1)[1].strip())
            self.assertEqual(data["claim"], "Eine Behauptung.")
            self.assertEqual(
                [line for line in data["reference"].splitlines() if line.strip()],
                ["[Page 1]", "First page.", "[Page 3]", "Third page."],
            )

    def test_joint_mode_handles_mixed_batch_and_single_pdf(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pdf = root / "source.pdf"
            with pymupdf.open() as document:
                document.new_page().insert_text((72, 72), "The vote is in June.")
                document.save(pdf)
            cases = [
                {"id": "B", "reference": {"text": "Reference"}, "claim": {"text": "Claim"}},
                {"id": "A", "booklet": {"path": pdf.name}, "claim": {"text": "Claim"}},
            ]
            inputs, outputs = root / "cases.jsonl", root / "predictions.jsonl"
            inputs.write_text("".join(json.dumps(c) + "\n" for c in cases))
            metrics = {"input_tokens": 10, "output_tokens": 2, "inference_time_ms": 1}
            joint = ('{"label":0,"passage_ids":["p1:0"]}', metrics)
            with patch("voting_nli.nli.cli.Model") as model, redirect_stderr(io.StringIO()), redirect_stdout(io.StringIO()) as stdout:
                model.return_value.get_response.side_effect = [("1", metrics), joint, joint]
                main(["--booklet-mode", "joint", "-i", str(inputs), "-o", str(outputs)])
                main(["check", "--booklet-mode", "joint", "--pdf", str(pdf), "--claim", "Claim"])
            rows = list(map(json.loads, outputs.read_text().splitlines()))
            self.assertEqual([r["label"] for r in rows], [1, 0])
            self.assertEqual(rows[1]["evidence"], json.loads(stdout.getvalue())["evidence"])
            self.assertEqual(rows[1]["evidence"][0]["page"], 1)
            self.assertEqual(rows[1]["metrics"], metrics)
            self.assertEqual(model.return_value.get_response.call_count, 3)

    def test_default_scoped_check_uses_proposal_bookmarks_and_verifies_disagreements(self):
        with tempfile.TemporaryDirectory() as directory:
            pdf = Path(directory) / "source.pdf"
            with pymupdf.open() as document:
                for number in range(1, 7):
                    document.new_page().insert_text((72, 72), f"Source paragraph number {number}.")
                document.set_toc([[1, "Named proposal", 4], [1, "Other proposal", 6]])
                document.save(pdf)

            metrics = {"input_tokens": 10, "output_tokens": 2, "inference_time_ms": 1}
            for initial_label, scoped_label, verified, expected_label in ((0, 0, None, 0), (0, 2, "1", 0), (1, 2, "2", 2)):
                with (
                    self.subTest(initial_label=initial_label, scoped_label=scoped_label, verified=verified),
                    patch("voting_nli.nli.cli.Model") as model,
                    redirect_stderr(io.StringIO()),
                    redirect_stdout(io.StringIO()) as stdout,
                ):
                    responses = [(str(initial_label), metrics)]
                    if initial_label == 0:
                        responses.append(('["p4:0"]', metrics))
                    responses.append((json.dumps({"label": scoped_label, "citations": [2]}), metrics))
                    if verified is not None:
                        responses.append((verified, metrics))
                    model.return_value.get_response.side_effect = responses
                    main(["check", "--pdf", str(pdf), "--claim", "Claim", "--vote", "Named proposal"])
                prediction = json.loads(stdout.getvalue())
                self.assertEqual(prediction["label"], expected_label)
                expected_pages = {5} if expected_label == 2 else {4, 5} if scoped_label == 0 else {4}
                self.assertEqual({quote["page"] for quote in prediction["evidence"]}, expected_pages)
                self.assertEqual(prediction["metrics"], {key: value * len(responses) for key, value in metrics.items()})
                prompt = model.return_value.get_response.call_args.args[0]
                self.assertNotIn("Source paragraph number 6.", prompt)
                if verified is not None:
                    self.assertIn("Source paragraph number 5.", prompt)
                    self.assertNotIn("Source paragraph number 4.", prompt)

            inputs, outputs = pdf.parent / "cases.jsonl", pdf.parent / "predictions.jsonl"
            inputs.write_text(json.dumps({
                "id": "A", "booklet": {"path": pdf.name}, "claim": {"text": "Claim"},
                "vote": "Named proposal",
            }) + "\n")
            responses = [("0", metrics), ('["p4:0"]', metrics), ('{"label":0,"citations":[2]}', metrics)]
            with patch("voting_nli.nli.cli.Model") as model, redirect_stderr(io.StringIO()):
                model.return_value.get_response.side_effect = responses * 2
                main(["--input", str(inputs), "--output", str(outputs)])
                web_prediction = check_booklet(pdf, "Claim", vote="Named proposal")
            self.assertEqual(json.loads(outputs.read_text()), {"id": "A", **web_prediction})
            self.assertEqual({quote["page"] for quote in web_prediction["evidence"]}, {4, 5})

    def test_batch_requires_both_paths(self):
        for arguments in ([], ["--input", "cases.jsonl"], ["--output", "predictions.jsonl"]):
            with (
                self.subTest(arguments=arguments),
                patch("voting_nli.nli.cli.Model") as model,
                redirect_stderr(io.StringIO()) as errors,
                self.assertRaises(SystemExit) as raised,
            ):
                main(["batch", *arguments])

            self.assertEqual(raised.exception.code, 2)
            self.assertIn("required", errors.getvalue())
            model.assert_not_called()

    def test_missing_booklet_rejected_before_overwriting_output(self):
        case = {
            "id": "booklet-example",
            "booklet": {"path": "booklets/example.pdf", "language": "de"},
            "claim": {"text": "Eine Behauptung.", "language": "de"},
        }
        with tempfile.TemporaryDirectory() as directory:
            input_path = Path(directory) / "cases.jsonl"
            output_path = Path(directory) / "predictions.jsonl"
            valid_case = {
                "id": "reference-example",
                "reference": {"text": "Reference text."},
                "claim": {"text": "Claim text."},
            }
            input_path.write_text(
                json.dumps(valid_case) + "\n" + json.dumps(case) + "\n", encoding="utf-8"
            )
            output_path.write_text("previous output\n", encoding="utf-8")
            errors = io.StringIO()
            with (
                patch("voting_nli.nli.cli.Model") as model,
                redirect_stderr(errors),
                self.assertRaises(SystemExit) as raised,
            ):
                main(["--input", str(input_path), "--output", str(output_path)])

            self.assertEqual(raised.exception.code, 1)
            self.assertIn("example.pdf", errors.getvalue())
            self.assertIn(f"{input_path}:2:", errors.getvalue())
            model.assert_not_called()
            self.assertEqual(output_path.read_text(encoding="utf-8"), "previous output\n")

    def test_mixed_reference_and_booklet_cases(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pdf = root / "booklets" / "example.pdf"
            pdf.parent.mkdir()
            with pymupdf.open() as document:
                document.new_page().insert_text((72, 72), "First page.")
                document.new_page()
                document.new_page().insert_text((72, 72), "Third page.")
                document.save(pdf)
                first_page_text = document[0].get_text(sort=True)
                third_page_text = document[2].get_text(sort=True)
            reference_case = {
                "id": "reference", "reference": {"text": "Reference text.", "language": "fr"},
                "vote": "Example proposal", "claim": {"text": "Eine Behauptung.", "language": "de"},
            }
            booklet_case = {
                "id": "booklet", "booklet": {"path": "booklets/example.pdf", "language": "de"},
                "vote": "Example proposal", "claim": {"text": "Un'affermazione.", "language": "it"},
            }
            cases = [reference_case, booklet_case, {**reference_case, "id": "second-reference"},
                     {**booklet_case, "id": "absolute-booklet", "booklet": {"path": str(pdf)}}]
            input_path = root / "cases.jsonl"
            output_path = root / "predictions.jsonl"
            input_path.write_text("".join(json.dumps(row) + "\n" for row in cases), encoding="utf-8")
            metrics = {"input_tokens": 120, "output_tokens": 1, "inference_time_ms": 10}
            stdout = io.StringIO()
            with (
                patch("voting_nli.nli.cli.Model") as model,
                redirect_stdout(stdout),
                redirect_stderr(io.StringIO()) as messages,
            ):
                model.return_value.get_response.side_effect = [
                    ("1", metrics), ("0", metrics), ('["p1:0"]', metrics),
                    ("2", metrics), ("0", metrics), ('["p3:0"]', metrics),
                ]
                main(["--input", str(input_path), "--output", str(output_path)])

            self.assertEqual(stdout.getvalue(), "")
            self.assertIn(f"Wrote 4 predictions to {output_path}.", messages.getvalue())
            predictions = [json.loads(line) for line in output_path.read_text().splitlines()]
            self.assertEqual([row["id"] for row in predictions], [case["id"] for case in cases])
            self.assertEqual([row["label"] for row in predictions], [1, 0, 2, 0])
            doubled = {key: value * 2 for key, value in metrics.items()}
            self.assertEqual([row["metrics"] for row in predictions], [metrics, doubled, metrics, doubled])
            self.assertEqual([row["evidence"] for row in predictions], [
                [], [{"page": 1, "text": first_page_text}],
                [], [{"page": 3, "text": third_page_text}],
            ])
            self.assertEqual(model.call_count, 1)
            raw_prompts = [call.args[0] for call in model.return_value.get_response.call_args_list]
            self.assertIn("same actor, proposal, event, and relevant timeframe", raw_prompts[0])
            self.assertIn("an unrelated topic, or silence about the claim is neutral", raw_prompts[0])
            self.assertIn("Classify the claim using only the supplied reference.", raw_prompts[1])
            self.assertIn("Do not include reasoning or any other text", raw_prompts[0])
            self.assertNotIn("Decide privately", raw_prompts[1])
            prompts = [json.loads(prompt.split("Input:", 1)[1].strip()) for prompt in raw_prompts]
            self.assertEqual(prompts[0]["reference"], "Reference text.")
            self.assertEqual(prompts[1]["claim"], booklet_case["claim"]["text"])
            self.assertEqual(prompts[1]["vote"], "Example proposal")
            self.assertEqual([line for line in prompts[1]["reference"].splitlines() if line.strip()],
                             ["[Page 1]", "First page.", "[Page 3]", "Third page."])
            self.assertEqual(prompts[1], prompts[4])
            self.assertEqual(prompts[2]["vote"], "Example proposal")

    def test_reference_label_recovery_requires_unambiguous_first_line(self):
        metrics = {"input_tokens": 10, "output_tokens": 4, "inference_time_ms": 5}
        model = Mock()
        classifier = Classifier(model)
        recovered = "2 \r\n \r\nThe source specifies an incompatible date."
        model.get_response.return_value = recovered, metrics
        with redirect_stderr(io.StringIO()):
            self.assertEqual(classifier.classify_reference("Référence.", "Behauptung."), (2, metrics))
            with self.assertRaisesRegex(ValueError, "Invalid NLI response"):
                classifier.classify("Reference.", "Claim.", claim_context="Host: Claim.")

        invalid = (
            "2\nReasoning follows without a blank line.",
            "2.\n\nThe source rules it out.",
            "Label: 2\n\nThe source rules it out.",
            "2\n\n1",
            "2\n\n1, 0",
            "2\n\nAn explanation.\n\n0",
        )
        for response in invalid:
            with self.subTest(response=response), redirect_stderr(io.StringIO()):
                model.get_response.return_value = response, metrics
                with self.assertRaisesRegex(ValueError, "Invalid NLI response"):
                    classifier.classify_reference("Reference.", "Claim.")

    def test_invalid_cases_preserve_existing_output(self):
        valid = {"id": "example", "claim": {"text": "Claim."}, "reference": {"text": "Reference."}}
        invalid_cases = [
            {"id": "missing-source", "claim": valid["claim"]},
            {**valid, "booklet": {"path": "example.pdf"}},
            {"id": "missing-path", "claim": valid["claim"], "booklet": {}},
            {**valid, "reference": {"text": " "}},
            {**valid, "id": " "},
            {**valid, "claim": None},
            {**valid, "vote": 42},
            [],
        ]
        for case in invalid_cases:
            with self.subTest(case=case), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                inputs = root / "cases.jsonl"
                outputs = root / "predictions.jsonl"
                inputs.write_text(json.dumps(case) + "\n", encoding="utf-8")
                outputs.write_text("previous output\n", encoding="utf-8")
                with (
                    patch("voting_nli.nli.cli.Model") as model,
                    redirect_stderr(io.StringIO()),
                    self.assertRaises(SystemExit) as raised,
                ):
                    main(["batch", "--input", str(inputs), "--output", str(outputs)])
                self.assertEqual(raised.exception.code, 1)
                model.assert_not_called()
                self.assertEqual(outputs.read_text(), "previous output\n")

    def test_output_cannot_overwrite_booklet(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pdf = root / "booklet.pdf"
            with pymupdf.open() as document:
                document.new_page().insert_text((72, 72), "Keep this source.")
                document.save(pdf)
            original = pdf.read_bytes()
            inputs = root / "cases.jsonl"
            inputs.write_text(json.dumps({"id": "booklet", "booklet": {"path": pdf.name},
                                          "claim": {"text": "Claim."}}) + "\n", encoding="utf-8")
            with (
                patch("voting_nli.nli.cli.Model") as model,
                redirect_stderr(io.StringIO()) as errors,
                self.assertRaises(SystemExit),
            ):
                main(["batch", "--input", str(inputs), "--output", str(pdf)])
            self.assertIn("must not overwrite", errors.getvalue())
            model.assert_not_called()
            self.assertEqual(pdf.read_bytes(), original)

    def test_nested_reference_and_claim(self):
        case = {
            "id": "example",
            "reference": {"text": "The vote was in December.", "language": "en"},
            "claim": {"text": "Die Abstimmung war im Dezember.", "language": "de"},
        }
        with tempfile.TemporaryDirectory() as directory:
            input_path = Path(directory) / "cases.jsonl"
            output_path = Path(directory) / "predictions.jsonl"
            cases = [case, {**case, "id": "second-example"}]
            input_path.write_text(
                "".join(json.dumps(row) + "\n" for row in cases), encoding="utf-8"
            )
            stdout = io.StringIO()
            metrics = [
                {"input_tokens": 120, "output_tokens": 8, "inference_time_ms": 125.5},
                {"input_tokens": 130, "output_tokens": 9, "inference_time_ms": 150.25},
            ]
            with (
                patch("voting_nli.nli.cli.Model") as model,
                redirect_stdout(stdout),
                redirect_stderr(io.StringIO()),
            ):
                model.return_value.get_response.side_effect = [("0", row) for row in metrics]
                main(["batch", "--input", str(input_path), "--output", str(output_path)])

            self.assertEqual(stdout.getvalue(), "")
            predictions = [
                json.loads(line) for line in output_path.read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual([row["id"] for row in predictions], [row["id"] for row in cases])
            self.assertEqual([row["label"] for row in predictions], [0, 0])
            self.assertEqual([row["metrics"] for row in predictions], metrics)
            self.assertEqual(model.return_value.get_response.call_count, 2)
            prompt = model.return_value.get_response.call_args.args[0]
            data = json.loads(prompt.split("Input:", 1)[1].strip())
            self.assertEqual(data, {
                "reference": case["reference"]["text"],
                "claim": case["claim"]["text"],
            })

    def test_help(self):
        source = Path(__file__).resolve().parents[1] / "src"
        environment = {
            key: value for key, value in os.environ.items()
            if key not in {"API_KEY", "BASE_URL", "MODEL"}
        }
        environment["PYTHONPATH"] = str(source)
        for arguments, expected in (
            ([], "commands:"),
            (["--help"], "Examples:"),
            (["--version"], "voting-nli 0.1.0"),
            (["batch", "--help"], "--input"),
            (["check", "--help"], "--claim"),
            (["dialogue", "--help"], "After an API failure"),
            (["audio", "--help"], "Ono_anna"),
        ):
            with self.subTest(arguments=arguments), tempfile.TemporaryDirectory() as directory:
                result = subprocess.run(
                    [sys.executable, "-m", "voting_nli", *arguments],
                    cwd=directory, env=environment, capture_output=True, text=True,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn(expected, result.stdout)
                self.assertEqual(result.stderr, "")

    def test_invalid_command_arguments_do_not_start_model(self):
        for arguments in (
            ["unknown"],
            ["check"],
            ["check", "--pdf", "booklet.pdf"],
            ["check", "--pdf", "booklet.pdf", "--claim", "Claim.", "--input", "cases.jsonl"],
            ["--input", "cases.jsonl", "check", "--pdf", "booklet.pdf", "--claim", "Claim."],
        ):
            with (
                self.subTest(arguments=arguments),
                patch("voting_nli.nli.cli.Model") as model,
                redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit) as raised,
            ):
                main(arguments)
            self.assertEqual(raised.exception.code, 2)
            model.assert_not_called()

    def test_batch_cannot_overwrite_input(self):
        with (
            patch("voting_nli.nli.cli.Model") as model,
            redirect_stderr(io.StringIO()) as errors,
            self.assertRaises(SystemExit) as raised,
        ):
            main(["batch", "-i", "cases.jsonl", "-o", "./cases.jsonl"])
        self.assertEqual(raised.exception.code, 2)
        self.assertIn("different files", errors.getvalue())
        model.assert_not_called()

    def test_malformed_or_empty_input_preserves_output(self):
        valid = {"id": "example", "claim": {"text": "Claim."}, "reference": {"text": "Reference."}}
        for contents, expected in (("", "contains no cases"), (json.dumps(valid) + "\n{", ":2:")):
            with self.subTest(contents=contents), tempfile.TemporaryDirectory() as directory:
                inputs = Path(directory) / "cases.jsonl"
                outputs = Path(directory) / "predictions.jsonl"
                inputs.write_text(contents, encoding="utf-8")
                outputs.write_text("previous output\n", encoding="utf-8")
                with (
                    patch("voting_nli.nli.cli.Model") as model,
                    redirect_stderr(io.StringIO()) as errors,
                    self.assertRaises(SystemExit) as raised,
                ):
                    main(["batch", "-i", str(inputs), "-o", str(outputs)])
                self.assertEqual(raised.exception.code, 1)
                self.assertIn(expected, errors.getvalue())
                self.assertEqual(outputs.read_text(), "previous output\n")
                model.assert_not_called()

    def test_failed_or_interrupted_batch_preserves_output_and_cleans_up(self):
        failures = [
            ValueError("Invalid NLI response: 'unknown'"),
            APIConnectionError(request=Request("POST", "https://example.invalid/v1/chat/completions")),
            OSError("Cannot write predictions"),
            KeyboardInterrupt(),
        ]
        for failure in failures:
            with self.subTest(failure=type(failure).__name__), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                inputs = root / "cases.jsonl"
                outputs = root / "predictions.jsonl"
                cases = [{"id": str(i), "claim": {"text": "Claim."},
                          "reference": {"text": "Reference."}} for i in range(2)]
                inputs.write_text("".join(json.dumps(case) + "\n" for case in cases), encoding="utf-8")
                outputs.write_text("previous output\n", encoding="utf-8")
                with (
                    patch("voting_nli.nli.cli.Model") as model,
                    redirect_stderr(io.StringIO()) as errors,
                    redirect_stdout(io.StringIO()) as stdout,
                    self.assertRaises(SystemExit) as raised,
                ):
                    model.return_value.get_response.side_effect = [("0", {}), failure]
                    main(["batch", "-i", str(inputs), "-o", str(outputs)])
                self.assertEqual(raised.exception.code, 130 if isinstance(failure, KeyboardInterrupt) else 1)
                self.assertEqual(outputs.read_text(), "previous output\n")
                self.assertEqual(set(root.iterdir()), {inputs, outputs})
                self.assertEqual(stdout.getvalue(), "")
                self.assertNotIn("Traceback", errors.getvalue())
                self.assertNotIn("Wrote", errors.getvalue())

    def test_check_failure_prints_error_without_json(self):
        for failure in (ValueError("Invalid NLI response"), RuntimeError("Cannot read PDF")):
            with (
                self.subTest(failure=failure),
                patch("voting_nli.nli.cli.check_booklet", side_effect=failure),
                redirect_stderr(io.StringIO()) as errors,
                redirect_stdout(io.StringIO()) as stdout,
                self.assertRaises(SystemExit) as raised,
            ):
                main(["check", "--pdf", "booklet.pdf", "--claim", "Claim."])
            self.assertEqual(raised.exception.code, 1)
            self.assertIn(str(failure), errors.getvalue())
            self.assertEqual(stdout.getvalue(), "")

    def test_evidence_failure_preserves_batch_output_and_cleans_up(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pdf = root / "booklet.pdf"
            with pymupdf.open() as document:
                document.new_page().insert_text((72, 72), "The vote is in June 2026.")
                document.save(pdf)
            inputs = root / "cases.jsonl"
            outputs = root / "predictions.jsonl"
            cases = [
                {"id": "reference", "reference": {"text": "Reference."}, "claim": {"text": "Claim."}},
                {"id": "booklet", "booklet": {"path": pdf.name}, "claim": {"text": "Vote in 2027."}},
            ]
            inputs.write_text("".join(json.dumps(case) + "\n" for case in cases), encoding="utf-8")
            outputs.write_text("previous output\n", encoding="utf-8")
            metrics = {"input_tokens": 100, "output_tokens": 1, "inference_time_ms": 10}
            with (
                patch("voting_nli.nli.cli.Model") as model,
                redirect_stderr(io.StringIO()) as errors,
                redirect_stdout(io.StringIO()) as stdout,
                self.assertRaises(SystemExit) as raised,
            ):
                model.return_value.get_response.side_effect = [
                    ("0", metrics), ("2", metrics), ("null", metrics), ("null", metrics),
                ]
                main(["batch", "-i", str(inputs), "-o", str(outputs)])
            self.assertEqual(raised.exception.code, 1)
            self.assertIn("evidence selection after two attempts", errors.getvalue())
            self.assertNotIn("Wrote", errors.getvalue())
            self.assertEqual(outputs.read_text(), "previous output\n")
            self.assertEqual(set(root.iterdir()), {inputs, outputs, pdf})
            self.assertEqual(stdout.getvalue(), "")

    def test_missing_configuration_prints_actionable_error_without_values(self):
        with (
            patch.dict(os.environ, {}, clear=True),
            patch("voting_nli.model.Settings.model_config", {"env_file": None}),
            patch("voting_nli.nli.cli.read_booklet", return_value="Reference."),
            redirect_stderr(io.StringIO()) as errors,
            self.assertRaises(SystemExit) as raised,
        ):
            main(["check", "--pdf", "booklet.pdf", "--claim", "Claim."])
        self.assertEqual(raised.exception.code, 1)
        self.assertIn("Set API_KEY and BASE_URL", errors.getvalue())
        self.assertNotIn("Traceback", errors.getvalue())

    def test_configuration_errors_do_not_expose_credentials(self):
        from voting_nli.config import Settings
        from pydantic import ValidationError

        with self.assertRaises(ValidationError) as invalid:
            Settings(_env_file=None, api_key={"value": "private-api-key"}, base_url="url", model="model")
        with (
            patch("voting_nli.nli.cli.Model", side_effect=invalid.exception),
            patch("voting_nli.nli.cli.read_booklet", return_value="Reference."),
            redirect_stderr(io.StringIO()) as errors,
            self.assertRaises(SystemExit) as raised,
        ):
            main(["check", "--pdf", "booklet.pdf", "--claim", "Claim."])
        self.assertEqual(raised.exception.code, 1)
        self.assertNotIn("private-api-key", errors.getvalue())


if __name__ == "__main__":
    unittest.main()
