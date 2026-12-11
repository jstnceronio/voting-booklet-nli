"""Argument registration and handlers for the batch and check commands."""

import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from voting_nli.cases import Case, load_cases, read_booklet
from voting_nli.model import Model
from voting_nli.nli import Classifier, LABEL_NAMES
from voting_nli.nli.classifier import DEFAULT_JOINT_BOOKLET


def add_commands(commands: argparse._SubParsersAction) -> None:
    batch = commands.add_parser(
        "batch", help="Classify cases from a JSONL file.",
        description="Classify reference and booklet cases, writing one JSON prediction per line.",
        epilog="Existing output is replaced only after every case succeeds.",
    )
    batch.add_argument(
        "-i", "--input", type=Path, required=True, metavar="JSONL",
        help="Input cases; booklet paths are relative to this file.",
    )
    batch.add_argument(
        "-o", "--output", type=Path, required=True, metavar="JSONL",
        help="Predictions file; parent directories are created automatically.",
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

    for command in (batch, check):
        command.add_argument(
            "--booklet-mode", choices=("joint", "separate"),
            default="joint" if DEFAULT_JOINT_BOOKLET else "separate",
            help="Predict the booklet verdict and evidence in one request or separately (default: %(default)s).",
        )


def _run_batch(args: argparse.Namespace) -> None:
    if args.input.resolve() == args.output.resolve():
        raise argparse.ArgumentError(None, "Input and output must be different files.")
    cases = load_cases(args.input, args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    print(f"Classifying {len(cases)} cases...", file=sys.stderr)
    classify_batch(cases, args.output, joint_booklet=args.booklet_mode == "joint")
    print(f"Wrote {len(cases)} predictions to {args.output}.", file=sys.stderr)


def _run_check(args: argparse.Namespace) -> None:
    result = check_booklet(args.pdf, args.claim, joint_booklet=args.booklet_mode == "joint")
    print(json.dumps(result, ensure_ascii=False))


def classify_batch(cases: list[Case], output_path: Path, *, joint_booklet: bool = DEFAULT_JOINT_BOOKLET) -> None:
    classifier = Classifier(Model(), joint_booklet=joint_booklet)
    with TemporaryDirectory(dir=output_path.parent, prefix=f".{output_path.name}.") as directory:
        temporary_path = Path(directory) / "predictions.jsonl"
        with temporary_path.open("w", encoding="utf-8") as outputs:
            for case in cases:
                label, evidence, metrics = classifier.classify_with_evidence(
                    reference=case.reference,
                    claim=case.claim,
                    vote=case.vote,
                    passages=case.passages,
                )
                prediction = {
                    "id": case.case_id,
                    "label": label,
                    "label_name": LABEL_NAMES[label],
                    "evidence": evidence,
                    "metrics": metrics,
                }
                outputs.write(json.dumps(prediction, ensure_ascii=False) + "\n")
        temporary_path.replace(output_path)


def check_booklet(
    pdf_path: Path, claim: str, *, vote: str | None = None, joint_booklet: bool = DEFAULT_JOINT_BOOKLET,
) -> dict:
    booklet = read_booklet(pdf_path)
    classifier = Classifier(Model(), joint_booklet=joint_booklet)
    label, evidence, metrics = classifier.classify_with_evidence(
        booklet.reference, claim, vote=vote, passages=booklet.passages,
    )
    return {
        "label": label,
        "label_name": LABEL_NAMES[label],
        "evidence": evidence,
        "metrics": metrics,
    }
