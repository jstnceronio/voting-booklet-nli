"""Argument registration and handlers for the batch and check commands."""

import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from voting_nli.cases import Case, load_cases, read_booklet
from voting_nli.model import Model
from voting_nli.nli.classifier import Classifier, InvalidNLILabelError, LABEL_NAMES


def add_commands(commands: argparse._SubParsersAction) -> None:
    batch = commands.add_parser(
        "batch", help="Classify cases from a JSONL file.",
        description="Classify reference and booklet cases, writing one JSON prediction per line.",
        epilog="Existing output is replaced when the batch completes.",
    )
    batch.add_argument(
        "-i", "--input", type=Path, required=True, metavar="JSONL",
        help="Input cases; booklet paths are relative to this file.",
    )
    batch.add_argument(
        "-o", "--output", type=Path, required=True, metavar="JSONL",
        help="Predictions file; parent directories are created automatically.",
    )
    batch.add_argument(
        "--allow-missing-evidence", action="store_true",
        help="Keep the label if evidence selection fails twice, for separate benchmark scoring.",
    )
    batch.add_argument(
        "--skip-invalid-labels", action="store_true",
        help="Skip cases with two invalid label responses so the benchmark can score them as missing.",
    )
    batch.set_defaults(handler=_run_batch)

    check = commands.add_parser(
        "check", help="Check one claim against a PDF booklet.",
        description="Check a claim against a PDF booklet and print a JSON prediction to stdout.",
    )
    check.add_argument(
        "--pdf", type=Path, required=True, metavar="PDF", help="Booklet with extractable text.",
    )
    check.add_argument(
        "--claim", required=True, metavar="TEXT", help="Claim to check; quote multiword claims.",
    )
    check.set_defaults(handler=_run_check)


def _run_batch(args: argparse.Namespace) -> None:
    if args.input.resolve() == args.output.resolve():
        raise argparse.ArgumentError(None, "Input and output must be different files.")
    cases = load_cases(args.input, args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    print(f"Classifying {len(cases)} cases...", file=sys.stderr)
    written = classify_batch(
        cases, args.output, allow_missing_evidence=args.allow_missing_evidence,
        skip_invalid_labels=args.skip_invalid_labels,
    )
    print(f"Wrote {written} predictions to {args.output}.", file=sys.stderr)


def _run_check(args: argparse.Namespace) -> None:
    result = check_booklet(args.pdf, args.claim)
    print(json.dumps(result, ensure_ascii=False))


def classify_batch(
    cases: list[Case], output_path: Path, *, allow_missing_evidence: bool = False,
    skip_invalid_labels: bool = False,
) -> int:
    classifier = Classifier(Model())
    written = 0
    with TemporaryDirectory(dir=output_path.parent, prefix=f".{output_path.name}.") as directory:
        temporary_path = Path(directory) / "predictions.jsonl"
        with temporary_path.open("w", encoding="utf-8") as outputs:
            for case in cases:
                try:
                    label, evidence, metrics = classifier.classify_with_evidence(
                        reference=case.reference,
                        claim=case.claim,
                        vote=case.vote,
                        passages=case.passages,
                        allow_missing_evidence=allow_missing_evidence,
                    )
                except InvalidNLILabelError:
                    if not skip_invalid_labels:
                        raise
                    print(f"Skipping case {case.case_id!r} after two invalid labels.", file=sys.stderr, flush=True)
                    continue
                prediction = {
                    "id": case.case_id,
                    "label": label,
                    "label_name": LABEL_NAMES[label],
                    "evidence": evidence,
                    "metrics": metrics,
                }
                outputs.write(json.dumps(prediction, ensure_ascii=False) + "\n")
                written += 1
        temporary_path.replace(output_path)
    return written


def check_booklet(pdf_path: Path, claim: str, *, vote: str | None = None) -> dict:
    booklet = read_booklet(pdf_path)
    classifier = Classifier(Model())
    label, evidence, metrics = classifier.classify_with_evidence(
        booklet.reference, claim, vote=vote, passages=booklet.passages,
    )
    return {
        "label": label,
        "label_name": LABEL_NAMES[label],
        "evidence": evidence,
        "metrics": metrics,
    }
