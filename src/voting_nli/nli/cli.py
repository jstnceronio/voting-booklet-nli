"""Argument registration and handlers for the batch and check commands."""

import argparse
from collections.abc import Callable
import json
import logging
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from voting_nli.cases import Case, Passage, load_cases, read_booklet
from voting_nli.model import Model
from voting_nli.nli import Classifier, LABEL_NAMES
from voting_nli.nli.evidence_rag import LocalEvidenceRetriever, augment_evidence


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
    check.add_argument("--vote", help="Source-language proposal title used for scoped evidence.")
    check.set_defaults(handler=_run_check)

    for command in (batch, check):
        command.add_argument(
            "--booklet-mode", choices=("joint", "scoped"), default="scoped",
            help="Choose joint or proposal-scoped inference (default: %(default)s).",
        )
        command.add_argument(
            "--evidence-rag", action="store_true",
            help="Use local retrieval to add one citation after a scoped booklet verdict.",
        )


def _run_batch(args: argparse.Namespace) -> None:
    if args.input.resolve() == args.output.resolve():
        raise argparse.ArgumentError(None, "Input and output must be different files.")
    cases = load_cases(args.input, args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    print(f"Classifying {len(cases)} cases...", file=sys.stderr)
    classify_batch(cases, args.output, joint_booklet=args.booklet_mode == "joint", evidence_rag=args.evidence_rag)
    print(f"Wrote {len(cases)} predictions to {args.output}.", file=sys.stderr)


def _run_check(args: argparse.Namespace) -> None:
    result = check_booklet(
        args.pdf, args.claim, vote=args.vote,
        joint_booklet=args.booklet_mode == "joint", evidence_rag=args.evidence_rag,
    )
    print(json.dumps(result, ensure_ascii=False))


def predict_case(classifier: Classifier, case: Case, *, retrieved: list[Passage] | None = None) -> dict:
    if retrieved is not None:
        label, evidence, metrics = classifier.classify_booklet_joint(retrieved, case.claim, case.vote, retrieved=True)
    elif case.passages is None:
        label, metrics = classifier.classify_reference(case.reference, case.claim, case.vote)
        evidence = []
    else:
        label, evidence, metrics = classifier.classify_with_evidence(
            reference=case.reference, claim=case.claim, vote=case.vote,
            passages=case.passages, outline=case.outline,
        )
    return {
        "id": case.case_id,
        "label": label,
        "label_name": LABEL_NAMES[label],
        "evidence": evidence,
        "metrics": metrics,
    }


def classify_batch(
    cases: list[Case], output_path: Path, *, joint_booklet: bool = False, evidence_rag: bool = False,
) -> None:
    if joint_booklet and evidence_rag:
        raise ValueError("--evidence-rag requires scoped booklet mode.")
    retriever = LocalEvidenceRetriever() if evidence_rag and any(case.passages is not None for case in cases) else None
    classifier = Classifier(Model(), joint_booklet=joint_booklet)
    with TemporaryDirectory(dir=output_path.parent, prefix=f".{output_path.name}.") as directory:
        temporary_path = Path(directory) / "predictions.jsonl"
        with temporary_path.open("w", encoding="utf-8") as outputs:
            for case in cases:
                prediction = predict_case(classifier, case)
                if retriever is not None:
                    prediction, _ = augment_evidence(classifier.model, retriever, case, prediction)
                outputs.write(json.dumps(prediction, ensure_ascii=False) + "\n")
        temporary_path.replace(output_path)


def check_case(
    case: Case, model: Model, *, booklet_mode: str = "scoped", evidence_rag: bool = False,
    retriever_factory: Callable[[], LocalEvidenceRetriever] | None = None,
    on_scoped_result: Callable[[dict], None] | None = None,
) -> dict:
    if booklet_mode != "scoped" and evidence_rag:
        raise ValueError("--evidence-rag requires scoped booklet mode.")
    classifier = Classifier(model, joint_booklet=booklet_mode == "joint")
    if booklet_mode == "retrieval-first" and case.passages is not None:
        retriever = (retriever_factory or LocalEvidenceRetriever)()
        return predict_case(classifier, case, retrieved=retriever.retrieve(case, []))

    prediction = predict_case(classifier, case)
    if evidence_rag and case.passages is not None and prediction["label"] in (0, 2):
        if on_scoped_result is not None:
            on_scoped_result(prediction)
        try:
            retriever = (retriever_factory or LocalEvidenceRetriever)()
        except Exception as error:
            logging.warning("Optional evidence retriever could not start (%s).", type(error).__name__)
            prediction["evidence_rag"] = "unavailable"
        else:
            prediction, trace = augment_evidence(classifier.model, retriever, case, prediction)
            if trace is not None:
                prediction["evidence_rag"] = trace["status"]
    return prediction


def check_booklet(
    pdf_path: Path, claim: str, *, vote: str | None = None, joint_booklet: bool = False, evidence_rag: bool = False,
    retriever_factory: Callable[[], LocalEvidenceRetriever] | None = None,
    model: Model | None = None, on_scoped_result: Callable[[dict], None] | None = None,
    retrieval_first: bool = False,
) -> dict:
    if retrieval_first and joint_booklet:
        raise ValueError("Select one booklet mode.")
    if evidence_rag and (joint_booklet or retrieval_first):
        raise ValueError("--evidence-rag requires scoped booklet mode.")
    booklet = read_booklet(pdf_path)
    model = model if model is not None else Model()
    case = Case("", booklet.reference, claim, vote=vote, passages=booklet.passages, outline=booklet.outline)
    mode = "retrieval-first" if retrieval_first else "joint" if joint_booklet else "scoped"
    prediction = check_case(
        case, model, booklet_mode=mode, evidence_rag=evidence_rag,
        retriever_factory=retriever_factory, on_scoped_result=on_scoped_result,
    )
    del prediction["id"]
    return prediction
