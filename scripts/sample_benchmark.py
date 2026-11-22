"""Select the first benchmark case for each task, language pair, and gold label."""

import argparse
import json
import os
from pathlib import Path


def dataset_row_id(case_id: str) -> str:
    return case_id[:-2] if case_id.endswith(("-A", "-B")) else case_id


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--exclude-cases", type=Path,
        help="Skip both tasks for each dataset row in this cases.jsonl file.",
    )

    args = parser.parse_args()
    source_dir = args.source_dir.resolve()
    output_dir = args.output_dir.resolve()
    if output_dir == source_dir:
        parser.error("Source and output directories must be different.")

    excluded_rows = set()
    if args.exclude_cases is not None:
        with args.exclude_cases.open(encoding="utf-8") as source:
            excluded_rows = {dataset_row_id(case["id"]) for case in map(json.loads, source)}

    with (source_dir / "expected-labels.jsonl").open(encoding="utf-8") as source:
        expected = {row["id"]: row for row in map(json.loads, source)}

    selected = {}
    with (source_dir / "cases.jsonl").open(encoding="utf-8") as source:
        for case in map(json.loads, source):
            case_id = case["id"]
            if dataset_row_id(case_id) in excluded_rows:
                continue
            source_key = "booklet" if "booklet" in case else "reference"
            original = case[source_key]
            group = (source_key, original["language"], case["claim"]["language"], expected[case_id]["label"])
            if group in selected:
                continue
            if source_key == "booklet":
                relative_pdf = os.path.relpath(source_dir / original["path"], output_dir)
                case["booklet"] = {**original, "path": relative_pdf}
            selected[group] = case

    output_dir.mkdir(parents=True, exist_ok=True)
    with (
        (output_dir / "cases.jsonl").open("w", encoding="utf-8") as cases,
        (output_dir / "expected-labels.jsonl").open("w", encoding="utf-8") as labels,
    ):
        for case in selected.values():
            cases.write(json.dumps(case, ensure_ascii=False) + "\n")
            labels.write(json.dumps(expected[case["id"]], ensure_ascii=False) + "\n")
    print(f"Selected {len(selected)} cases.")


if __name__ == "__main__":
    main()
