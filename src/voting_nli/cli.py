"""CLI commands for batch NLI and individual booklet checks."""

import argparse
import json
from importlib.metadata import version
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from openai import OpenAIError
from pydantic import ValidationError

from voting_nli.cases import Case, load_cases, read_booklet
from voting_nli.model import Model
from voting_nli.nli import Classifier, InvalidNLILabelError

LABEL_NAMES = ["entailment", "neutral", "contradiction"]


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


def check_booklet(pdf_path: Path, claim: str) -> dict:
    booklet = read_booklet(pdf_path)
    classifier = Classifier(Model())
    label, evidence, metrics = classifier.classify_with_evidence(
        booklet.reference, claim, passages=booklet.passages,
    )

    return {
        "label": label,
        "label_name": LABEL_NAMES[label],
        "evidence": evidence,
        "metrics": metrics,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="voting-nli",
        description="Check claims against voting booklets or reference text.",
        epilog=(
            "Examples:\n"
            "  voting-nli batch --input cases.jsonl --output runs/predictions.jsonl\n"
            '  voting-nli check --pdf booklet.pdf --claim "The vote is in June."\n\n'
            "Run voting-nli COMMAND --help for command options.\n"
            "Model requests require API_KEY, BASE_URL and MODEL in the environment or .env."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {version('voting-nli')}"
    )

    commands = parser.add_subparsers(dest="command", title="commands")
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
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return

    try:
        if args.command == "check":
            result = check_booklet(args.pdf, args.claim)
            print(json.dumps(result, ensure_ascii=False))
            return

        if args.input.resolve() == args.output.resolve():
            parser.error("Input and output must be different files.")

        cases = load_cases(args.input, args.output)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        print(f"Classifying {len(cases)} cases...", file=sys.stderr)
        written = classify_batch(
            cases, args.output, allow_missing_evidence=args.allow_missing_evidence,
            skip_invalid_labels=args.skip_invalid_labels,
        )
        print(f"Wrote {written} predictions to {args.output}.", file=sys.stderr)

    except ValidationError:
        parser.exit(
            1, "voting-nli: error: Invalid model configuration. Set API_KEY, BASE_URL "
            "and MODEL in your environment or .env.\n",
        )
    except (ValueError, OSError, RuntimeError, OpenAIError) as error:
        parser.exit(1, f"voting-nli: error: {error}\n")
    except KeyboardInterrupt:
        parser.exit(130, "\nvoting-nli: interrupted.\n")


if __name__ == "__main__":
    main()
