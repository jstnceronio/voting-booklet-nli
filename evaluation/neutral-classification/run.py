"""Run paired Task A variants on frozen cases, sharing exact model requests within a case."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

from openai import APIConnectionError, APIStatusError

from voting_nli.evaluation.run_benchmark import _prepare_inputs, _score, _write_json, _write_text
from voting_nli.evaluation.evaluate import label_of, read_jsonl
from voting_nli.model import Model
from voting_nli.nli.classifier import CLASSIFICATION_VARIANTS, Classifier
from voting_nli.nli.cli import predict_case
from voting_nli.nli.evidence_rag import LocalEvidenceRetriever, augment_evidence


class PairedModel:
    """Share responses between variants, never between independent repetitions."""
    def __init__(self, client, directory):
        self.client = client
        self.directory = directory
        self.counts = Counter()
        self.calls = []

    def get_response(self, message, *, stage="model"):
        digest = sha256((stage + "\0" + message).encode()).hexdigest()
        self.counts[digest] += 1  # An identical retry within a variant needs its own call.
        path = self.directory / f"{digest}-{self.counts[digest]}.json"
        reused = path.exists()
        if reused:
            answer, usage = json.loads(path.read_text())
        else:
            answer, usage = self.client.get_response(message, stage=stage)
            _write_json(path, [answer, usage])
        self.calls.append(dict(stage=stage, reused=reused, **usage))
        return answer, usage


def run(args):
    cases, inputs, pdfs = _prepare_inputs(args, read_jsonl)
    root = args.output_dir
    client = Model()
    identity = dict(model=client.settings.model, endpoint=sha256(client.settings.base_url.encode()).hexdigest(),
                    inputs={k: sha256(v).hexdigest() for k, v in inputs.items()},
                    booklets=pdfs, variants=args.variants)
    manifest = root / "manifest.json"
    if manifest.exists():
        if json.loads(manifest.read_text()) != identity:
            raise ValueError("Use a new output directory for changed inputs, model or variants")
    else:
        root.mkdir(parents=True)
        _write_json(manifest, identity)
    retriever = LocalEvidenceRetriever()
    for variant in args.variants:
        folder = root / variant
        (folder / "checkpoints").mkdir(parents=True, exist_ok=True)
        for name, data in inputs.items():
            (folder / name).write_bytes(data)

    def process(index, case):
        cache = root / "calls" / str(index)
        cache.mkdir(parents=True, exist_ok=True)
        for variant in args.variants:
            target = root / variant / "checkpoints" / f"{index:06}.json"
            if target.exists():
                row = json.loads(target.read_text())
                for field in ("scoped", "prediction"):
                    if row[field]["id"] != case.case_id or label_of(row[field])[1] is not None:
                        raise AssertionError(f"Invalid checkpoint in {target}")
                continue
            model = PairedModel(client, cache)
            trace = {}
            started = perf_counter()
            classifier = Classifier(model, variant=variant)
            scoped = predict_case(classifier, case, trace=trace, retriever=retriever if variant == "E" else None)
            prediction, rag = augment_evidence(model, retriever, case, scoped)
            if rag and rag["status"] in {"retrieval_error", "selection_error"}:
                raise RuntimeError(rag["status"])
            _write_json(target, dict(trace=trace, scoped=scoped, prediction=prediction,
                                     selector=rag["status"] if rag else None, calls=model.calls,
                                     elapsed_ms=(perf_counter() - started) * 1000))

    pending = list(enumerate(cases))
    for attempt in range(3):
        failed = []
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            jobs = {pool.submit(process, i, c): (i, c) for i, c in pending}
            for j, job in enumerate(as_completed(jobs), 1):
                i, case = jobs[job]
                try:
                    job.result()
                except (ValueError, RuntimeError, TimeoutError, APIStatusError, APIConnectionError) as exc:
                    if isinstance(exc, APIStatusError) and exc.status_code in (401, 402, 403, 404):
                        for other in jobs:
                            other.cancel()
                        raise
                    failed.append((i, case))
                    print(f"Failed {case.case_id}: {type(exc).__name__}")
                    # Invalid outputs must not replay forever. Keep shared upstream calls
                    # if another variant already succeeded on this case.
                    cache = root / "calls" / str(i)
                    if not (root / args.variants[0] / "checkpoints" / f"{i:06}.json").exists():
                        cache.rename(cache.with_name(f"{i}-failed-{perf_counter()}"))
                else:
                    print(f"Pass {attempt+1} {j}/{len(jobs)} saved {case.case_id}", flush=True)
        pending = failed
        if not pending:
            break

    for variant in args.variants:
        folder = root / variant
        checkpoints = [json.loads(p.read_text()) for p in sorted((folder / "checkpoints").glob("*.json"))]
        for field in ("scoped", "prediction"):
            _score(folder, cases, {row[field]["id"]: row[field] for row in checkpoints}, baseline=field=="scoped")
        _write_text(folder / "traces.jsonl", "".join(
            json.dumps({"id": row["prediction"]["id"], **row["trace"], "calls": row["calls"],
                        "selector": row["selector"], "elapsed_ms": row["elapsed_ms"]}) + "\n"
            for row in checkpoints))
    if pending:
        raise SystemExit("Incomplete run. Re-run with the same arguments to resume.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ["cases", "expected", "booklets-dir", "output-dir"]:
        parser.add_argument("--" + option, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--variants", required=True, nargs="+", choices=CLASSIFICATION_VARIANTS)
    args = parser.parse_args()
    if args.workers < 1 or len(set(args.variants)) != len(args.variants):
        parser.error("Use positive workers and distinct variants.")
    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    with args.output_dir.with_name(f".{args.output_dir.name}.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("An experiment is already running in this output directory.")
        run(args)
