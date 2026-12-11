"""Score both variants using the starter evaluator and summarize paired request costs."""
import argparse
import json
from math import ceil
from pathlib import Path
from statistics import mean, median
import subprocess
import sys


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sample", type=Path, help="Directory with cases, expected labels and records/")
    parser.add_argument("evaluator", type=Path)
    args = parser.parse_args()
    root = args.sample
    case_ids = [case["id"] for case in read_rows(root / "cases.jsonl")]
    summary = {}
    for variant in ("separate", "joint"):
        rows = [
            json.loads((root / "records" / f"{case_id}.{variant}.json").read_text())
            for case_id in case_ids
        ]
        predictions = [r["prediction"] for r in rows if "prediction" in r]
        predictions_path = root / f"{variant}-predictions.jsonl"
        predictions_path.write_text("".join(json.dumps(p, ensure_ascii=False) + "\n" for p in predictions))
        scores_path = root / f"{variant}-scores.json"
        subprocess.run([
            sys.executable, args.evaluator, "--cases", root / "cases.jsonl", "--expected",
            root / "expected-labels.jsonl", "--predictions", predictions_path, "--json", scores_path,
        ], check=True)
        task = json.loads(scores_path.read_text())["tasks"]["A"]
        calls = [c for row in rows for c in row["calls"]]
        durations = sorted(row["wall_seconds"] for row in rows)
        summary[variant] = {
            "cases": len(rows), "missing": len(rows) - len(predictions), "calls": len(calls),
            "repair_calls": sum(len(r["calls"]) - len({c["stage"] for c in r["calls"]}) for r in rows),
            "calls_without_token_usage": sum(c.get("input_tokens") is None for c in calls),
            "input_tokens_per_case": sum(c.get("input_tokens") or 0 for c in calls) / len(rows),
            "output_tokens_per_case": sum(c.get("output_tokens") or 0 for c in calls) / len(rows),
            "median_seconds": median(durations), "p90_seconds": durations[ceil(.9 * len(rows)) - 1],
            "mean_seconds": mean(durations), "macro_f1": task["macro_f1"], "evidence": task["evidence"],
            "failed_ids": [r["id"] for r in rows if "error" in r],
        }
    (root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
