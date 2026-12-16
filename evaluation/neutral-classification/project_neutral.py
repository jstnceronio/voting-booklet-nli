"""Replay F from D or G from B. Protection only skips downstream calls."""
import argparse
import json
from pathlib import Path

from voting_nli.cases import load_cases
from voting_nli.evaluation.run_benchmark import _score, _write_text


def project(row):
    trace = row["trace"]
    if trace["initial_label"] != 1 or trace["scoped_label"] != 2:
        return row
    calls = [c for c in row["calls"] if c["stage"] in {"NLI classification", "proposal evidence and verdict"}]
    if len(calls) < 2 or trace["pre_scoped_label"] != 1:
        raise ValueError("Expected a genuine neutral verdict and a completed proposal pass")
    # The classifier first totals scoped attempts, then adds the initial call.
    metrics = {k: calls[0][k] + sum(c[k] for c in calls[1:]) if all(c[k] is not None for c in calls) else None
               for k in ("input_tokens", "output_tokens", "inference_time_ms")}
    prediction = dict(row["scoped"], label=1, label_name="neutral", evidence=[], metrics=metrics)
    return dict(row, trace=dict(trace, reason="protected_neutral", verification_label=None, final_label=1),
                calls=calls, selector=None, scoped=prediction, prediction=prediction)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path)
    parser.add_argument("--booklets-dir", type=Path, required=True)
    parser.add_argument("--variant", choices=("F", "G"), required=True)
    args = parser.parse_args()
    parent = {"F": "D", "G": "B"}[args.variant]
    source, target = args.experiment / parent, args.experiment / args.variant
    cases = load_cases(source / "cases.jsonl", target / "predictions.jsonl", booklets_dir=args.booklets_dir)
    rows = []
    for index, case in enumerate(cases):
        row = project(json.loads((source / "checkpoints" / f"{index:06}.json").read_text()))
        if row["prediction"]["id"] != case.case_id:
            raise ValueError("Checkpoint does not match case order")
        rows.append(row)
    target.mkdir()
    for name in ("cases.jsonl", "expected-labels.jsonl"):
        (target / name).write_bytes((source / name).read_bytes())
    for key in ("scoped", "prediction"):
        _score(target, cases, {r[key]["id"]: r[key] for r in rows}, baseline=key == "scoped")
    _write_text(target / "traces.jsonl", "".join(
        json.dumps(dict(id=r["prediction"]["id"], **r["trace"], calls=r["calls"],
                        selector=r["selector"], projected_from=parent)) + "\n" for r in rows))


if __name__ == "__main__":
    main()
