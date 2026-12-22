"""Run and score a resumable benchmark with the production scoped evidence pipeline."""

import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime, timezone
import fcntl
from hashlib import file_digest, sha256
from itertools import islice
import json
from math import ceil
from pathlib import Path
from statistics import mean, median
import subprocess
import sys
from time import perf_counter
from typing import Callable

from openai import APIStatusError
from pydantic import ValidationError

from voting_nli.cases import Case, load_cases, required_text, resolve_booklet_path
from voting_nli.model import Model, claim_deadline, claim_timeout_limits
from voting_nli.nli import Classifier
from voting_nli.nli.cli import add_classification_variant, check_case, predict_case
from voting_nli.nli.evidence_rag import (
    EMBEDDING_MODEL, EMBEDDING_REVISION, INDEX_VERSION, LocalEvidenceRetriever, augment_evidence,
)

DEFAULT_DATA = Path("data")


def _write_text(path: Path, text: str) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def _write_json(path: Path, data: dict) -> None:
    _write_text(path, json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def _file_hash(path: Path) -> str:
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def _unique_ids(rows: list[dict], path: Path) -> set[str]:
    ids = set()
    for row in rows:
        case_id = required_text(row, "id")
        if case_id in ids:
            raise ValueError(f"{path} contains duplicate ID {case_id!r}.")
        ids.add(case_id)
    return ids


def _prepare_inputs(
    args: argparse.Namespace, read_jsonl: Callable[[Path], list[dict]],
) -> tuple[list[Case], dict[str, bytes], dict[str, str]]:
    inputs = {"cases.jsonl": args.cases.read_bytes(), "expected-labels.jsonl": args.expected.read_bytes()}
    raw_cases, expected = read_jsonl(args.cases), read_jsonl(args.expected)
    if _unique_ids(raw_cases, args.cases) != _unique_ids(expected, args.expected):
        raise ValueError("Case and gold IDs must match exactly.")
    for row in expected:
        label, passage = row.get("label"), row.get("reference")
        if type(label) is not int or label not in (0, 1, 2):
            raise ValueError(f"Invalid gold label for {row['id']!r}.")
        if passage is not None and not isinstance(passage, str):
            raise ValueError(f"Invalid gold passage for {row['id']!r}.")

    cases = load_cases(args.cases, args.output_dir / "predictions.jsonl", booklets_dir=args.booklets_dir)
    booklets = {row["booklet"]["path"] for row in raw_cases if "booklet" in row}
    pdfs = {
        path: _file_hash(resolve_booklet_path(path, args.cases.parent, args.booklets_dir))
        for path in sorted(booklets)
    }
    if args.cases.read_bytes() != inputs["cases.jsonl"] or args.expected.read_bytes() != inputs["expected-labels.jsonl"]:
        raise ValueError("Benchmark inputs changed during validation. Run the command again.")
    return cases, inputs, pdfs


def _predict_to_checkpoint(predict: Callable[[Case], dict], case: Case, path: Path, measure_latency: bool) -> dict | None:
    started = perf_counter()
    try:
        prediction = predict(case)
    except APIStatusError as error:
        if error.status_code in (401, 402, 403, 404):
            raise RuntimeError(f"Apertus rejected the benchmark request (HTTP {error.status_code}).") from error
        failure = {"id": case.case_id, "error": type(error).__name__, "http_status": error.status_code}
    except Exception as error:
        failure = {"id": case.case_id, "error": type(error).__name__}
        if isinstance(error, (ValueError, TimeoutError)):
            failure["detail"] = str(error)
    else:
        if measure_latency:
            prediction["_wall_ms"] = (perf_counter() - started) * 1000
        _write_json(path, prediction)
        return None
    if measure_latency:
        failure["wall_ms"] = (perf_counter() - started) * 1000
    return failure


def _predict_pending(
    predict: Callable[[Case], dict], checkpoints: list[tuple[Case, Path]], workers: int, failure_path: Path,
    *, measure_latency: bool = False,
) -> None:
    pending = [(case, path) for case, path in checkpoints if not path.exists()]
    total = len(checkpoints)
    completed = total - len(pending)
    print(f"Benchmark: {total} cases, {completed} saved, {len(pending)} pending.", file=sys.stderr)
    remaining = iter(pending)
    with failure_path.open("a", encoding="utf-8") as failures, ThreadPoolExecutor(max_workers=workers) as pool:
        active = {
            pool.submit(_predict_to_checkpoint, predict, case, path, measure_latency): case
            for case, path in islice(remaining, workers)
        }
        while active:
            finished, _ = wait(active, return_when=FIRST_COMPLETED)
            for future in finished:
                case = active.pop(future)
                failure = future.result()
                if failure is not None:
                    failures.write(json.dumps(failure, ensure_ascii=False) + "\n")
                    failures.flush()
                completed += 1
                status = "saved" if failure is None else f"failed ({failure['error']})"
                print(f"Benchmark {completed}/{total}: {case.case_id} {status}.", file=sys.stderr)
            for case, path in islice(remaining, len(finished)):
                active[pool.submit(_predict_to_checkpoint, predict, case, path, measure_latency)] = case


def _read_checkpoints(
    checkpoints: list[tuple[Case, Path]], label_of: Callable[[dict], tuple[int, str | None]],
) -> dict[str, dict]:
    predictions = {}
    for case, path in checkpoints:
        if not path.exists():
            continue
        row = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(row, dict) or row.get("id") != case.case_id or label_of(row)[1] is not None:
            raise ValueError(f"Invalid saved prediction in {path}.")
        predictions[case.case_id] = row
    return predictions


def _score(root: Path, cases: list[Case], predictions: dict[str, dict], *, baseline: bool = False) -> None:
    prefix = "baseline-" if baseline else ""
    destination = root / f"{prefix}predictions.jsonl"
    _write_text(destination, "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in predictions.values()))
    temporary = root / f"{prefix}scores.evaluator.json.tmp"
    evaluation = subprocess.run([
        sys.executable, str(Path(__file__).with_name("evaluate.py")),
        "--cases", str(root / "cases.jsonl"), "--expected", str(root / "expected-labels.jsonl"),
        "--predictions", str(destination), "--json", str(temporary),
    ], stdout=subprocess.PIPE, text=True, check=True)
    print(evaluation.stdout, end="")
    report = json.loads(temporary.read_text(encoding="utf-8"))
    for task, result in report["tasks"].items():
        missing = sum(
            case.case_id not in predictions and task == ("A" if case.passages is not None else "B")
            for case in cases
        )
        result["missing_predictions"] = missing
        print(f"Task {task} missing predictions: {missing}/{result['cases']}.")
    _write_json(root / f"{prefix}scores.json", report)
    temporary.unlink()
    print(f"Predictions and scores saved to {root}.")


def _write_latency(root: Path, predictions: dict[str, dict], failures: list[dict]) -> None:
    times = {case_id: {"wall_ms": row.pop("_wall_ms"), "status": "complete"}
             for case_id, row in predictions.items()}
    failed = {row["id"]: {"wall_ms": row["wall_ms"], "status": "failed", "error": row["error"]}
              for row in failures if row["id"] not in times}

    def summary(rows: dict[str, dict]) -> dict:
        ordered = sorted(row["wall_ms"] for row in rows.values())
        if not ordered:
            return {"count": 0}
        return {"count": len(ordered), "mean_ms": mean(ordered), "median_ms": median(ordered),
                "p90_ms": ordered[ceil(len(ordered) * 0.9) - 1]}

    _write_json(root / "latency.json", {
        "all_cases": summary({**times, **failed}), "successful_cases": summary(times), "cases": {**times, **failed},
    })


def run_benchmark(args: argparse.Namespace) -> None:
    try:
        from voting_nli.evaluation.evaluate import label_of, read_jsonl
    except ModuleNotFoundError as error:
        raise RuntimeError("Install evaluator dependencies with uv pip install rapidfuzz scikit-learn.") from error

    cases, inputs, pdfs = _prepare_inputs(args, read_jsonl)
    baseline = None
    if args.baseline_predictions is not None:
        existing = read_jsonl(args.baseline_predictions)
        case_ids = {case.case_id for case in cases}
        if not _unique_ids(existing, args.baseline_predictions) <= case_ids:
            raise ValueError("Baseline predictions contain case IDs outside the supplied inputs.")
        baseline = {row["id"]: row for row in existing}
        if any(label_of(row)[1] is not None for row in existing):
            raise ValueError("Baseline contains an invalid verdict.")
    model = Model()
    identity = {
        "version": 1,
        "booklet_mode": args.booklet_mode,
        "model": model.settings.model,
        "endpoint_sha256": sha256(model.settings.base_url.encode()).hexdigest(),
        "inputs_sha256": {name: sha256(data).hexdigest() for name, data in inputs.items()},
        "booklets_sha256": pdfs,
    }
    if args.classification_variant != "A":
        identity["classification_variant"] = args.classification_variant
        identity["augment_evidence"] = args.evidence_rag
    budget, request_timeout = claim_timeout_limits(evidence_rag=args.evidence_rag)
    if args.web_mode is not None:
        identity.update(
            booklet_mode=args.web_mode,
            browser_limits={"claim_seconds": budget, "request_seconds": request_timeout},
        )
    needs_index = args.evidence_rag or args.web_mode == "retrieval-first" or args.classification_variant == "E"
    if needs_index:
        identity["evidence_rag"] = {
            "embedding_model": EMBEDDING_MODEL, "revision": EMBEDDING_REVISION, "index_version": INDEX_VERSION,
        }
        if baseline is not None:
            baseline_content = json.dumps(baseline, ensure_ascii=False, sort_keys=True).encode()
            identity["baseline_predictions_sha256"] = sha256(baseline_content).hexdigest()
    root = args.output_dir
    root.parent.mkdir(parents=True, exist_ok=True)
    with (root.parent / f".{root.name}.lock").open("a", encoding="utf-8") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError(f"A benchmark is already running in {root}.") from error
        manifest = root / "benchmark.json"
        if args.resume:
            if json.loads(manifest.read_text(encoding="utf-8")) != identity:
                raise ValueError("Resume requires the same input files, booklets, pipeline, model and endpoint.")
            if any((root / name).read_bytes() != data for name, data in inputs.items()):
                raise ValueError("The saved scoring inputs differ from the supplied inputs.")
        else:
            if root.exists():
                raise ValueError(f"{root} already exists. Use --resume or choose a new --output-dir.")
            root.mkdir()
            for name, data in inputs.items():
                (root / name).write_bytes(data)
            _write_json(manifest, identity)

        directory = root / "checkpoints"
        directory.mkdir(exist_ok=True)
        checkpoints = [
            (case, directory / f"{index:06d}.json") for index, case in enumerate(cases)
            if baseline is None or case.case_id in baseline
        ]
        if args.resume:
            _read_checkpoints(checkpoints, label_of)
        classifier = Classifier(model, variant=args.classification_variant,
                                proposal_first=args.booklet_mode == "proposal-first")
        retriever = LocalEvidenceRetriever() if needs_index else None

        def predict(case: Case) -> dict:
            if args.web_mode is not None:
                client = Model(
                    timeout_seconds=request_timeout, max_retries=0, deadline=claim_deadline(perf_counter(), budget),
                )
                try:
                    return check_case(case, client, booklet_mode=args.web_mode, evidence_rag=args.evidence_rag,
                                      retriever_factory=lambda: retriever, variant=args.classification_variant)
                finally:
                    client.client.close()
            trace = {} if args.booklet_mode == "proposal-first" and case.passages is not None else None
            prediction = (predict_case(classifier, case, retriever=retriever, trace=trace)
                          if baseline is None else baseline[case.case_id])
            if trace is not None:
                prediction["_proposal_trace"] = trace
            if not args.evidence_rag or retriever is None:
                return prediction
            result, trace = augment_evidence(model, retriever, case, prediction)
            return {**result, "_rag_trace": trace} if trace is not None else result

        failures = root / "failures.jsonl"
        _predict_pending(predict, checkpoints, args.workers, failures, measure_latency=args.web_mode is not None)
        predictions = _read_checkpoints(checkpoints, label_of)
        if args.web_mode is not None:
            _write_latency(root, predictions, read_jsonl(failures))
        if args.booklet_mode == "proposal-first":
            _write_json(root / "proposal-traces.json", {
                case_id: row.pop("_proposal_trace") for case_id, row in predictions.items() if "_proposal_trace" in row
            })
        traces = {case_id: row.pop("_rag_trace") for case_id, row in predictions.items() if "_rag_trace" in row}
        if args.evidence_rag and args.web_mode is None:
            _write_text(root / "rag-candidates.jsonl", "".join(
                json.dumps({"id": case_id, **trace}, ensure_ascii=False) + "\n" for case_id, trace in traces.items()
            ))
        _score(root, cases, predictions)
        if baseline is not None:
            from voting_nli.evaluation.rag_comparison import compare_evidence

            _score(root, cases, baseline, baseline=True)
            comparison = compare_evidence(
                read_jsonl(root / "cases.jsonl"), read_jsonl(root / "expected-labels.jsonl"),
                baseline, predictions, traces,
            )
            _write_json(root / "rag-comparison.json", comparison)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, default=DEFAULT_DATA / "cases.jsonl",
                        help="Prepared Task A and/or B inputs (default: %(default)s).")
    parser.add_argument("--expected", type=Path, default=DEFAULT_DATA / "expected-labels.jsonl",
                        help="Matching gold labels for scoring (default: %(default)s).")
    parser.add_argument("--booklets-dir", type=Path, help="Directory containing the Task A PDFs.")
    parser.add_argument("--output-dir", type=Path, help="New run directory, or an existing run with --resume.")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--resume", action="store_true", help="Continue a run using its saved predictions.")
    parser.add_argument("--evidence-rag", action="store_true", help="Add a retrieved quote after a scoped verdict.")
    parser.add_argument("--baseline-predictions", type=Path, help="Replay evidence selection on saved verdicts.")
    parser.add_argument("--booklet-mode", choices=("scoped", "proposal-first"), default="scoped",
                        help="Choose the Task A classification order before optional evidence retrieval.")
    parser.add_argument("--web-mode", choices=("scoped", "retrieval-first"), help="Benchmark a browser claim mode with interactive model timeouts and wall-clock timings.")
    add_classification_variant(parser)
    args = parser.parse_args(argv)
    if args.booklet_mode == "proposal-first" and (
        args.web_mode or args.baseline_predictions or args.classification_variant != "A"
    ):
        parser.error("proposal-first requires fresh CLI inference with classifier A")
    if args.classification_variant != "A" and (args.baseline_predictions or args.web_mode == "retrieval-first"):
        parser.error("--classification-variant requires fresh scoped inference")
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    if args.resume and args.output_dir is None:
        parser.error("--resume requires --output-dir")
    if args.baseline_predictions is not None and not args.evidence_rag:
        parser.error("--baseline-predictions requires --evidence-rag")
    if args.web_mode is not None and args.baseline_predictions is not None:
        parser.error("--web-mode requires fresh predictions")
    if args.web_mode == "retrieval-first" and args.evidence_rag:
        parser.error("--evidence-rag requires scoped booklet mode")
    if args.output_dir is None:
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        args.output_dir = Path("runs") / f"benchmark-{timestamp}"
    args.output_dir = args.output_dir.resolve()
    try:
        run_benchmark(args)
    except ValidationError:
        parser.exit(1, "Benchmark: set API_KEY, BASE_URL and MODEL in your environment or .env.\n")
    except KeyboardInterrupt:
        parser.exit(130, f"Benchmark interrupted. Resume with --output-dir {args.output_dir} --resume.\n")
    except (ValueError, OSError, RuntimeError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Benchmark: {error}\n")


if __name__ == "__main__":
    main()
