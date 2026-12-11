"""Run independent, paired Task A predictions and record all application-level calls."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random
from time import perf_counter

from voting_nli.cases import load_cases
from voting_nli.model import Model
from voting_nli.nli import Classifier, LABEL_NAMES


class Meter:
    def __init__(self, model):
        self.model = model
        self.calls = []

    def get_response(self, prompt, *, stage):
        call = {"stage": stage}
        self.calls.append(call)
        answer, usage = self.model.get_response(prompt, stage=stage)
        call.update(usage)
        return answer, usage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--joint-only", action="store_true", help="Replay a revised joint prompt on the pilot.")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cases = load_cases(args.cases, args.out / "results.jsonl")
    model = Model()
    random.Random(20261214).shuffle(cases)

    def compare(item):
        index, case = item
        order = ("separate", "joint") if index % 2 == 0 else ("joint", "separate")
        for variant in (("joint",) if args.joint_only else order):
            path = args.out / f"{case.case_id}.{variant}.json"
            if path.exists():
                continue
            meter = Meter(model)
            classifier = Classifier(meter, joint_booklet=variant == "joint")
            started = perf_counter()
            row = {"id": case.case_id, "variant": variant, "model": model.settings.model}
            try:
                label, evidence, metrics = classifier.classify_with_evidence(
                    case.reference, case.claim, case.vote, case.passages,
                )
                row["prediction"] = dict(id=case.case_id, label=label, label_name=LABEL_NAMES[label],
                                         evidence=evidence, metrics=metrics)
            except Exception as error:
                row["error"] = type(error).__name__
                if isinstance(error, ValueError):
                    row["validation_error"] = str(error)[:300]
            row.update(wall_seconds=perf_counter() - started, calls=meter.calls)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(row, ensure_ascii=False) + "\n")
            tmp.replace(path)
            print(case.case_id, variant, row.get("error", "ok"), flush=True)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(compare, enumerate(cases)))


if __name__ == "__main__":
    main()
