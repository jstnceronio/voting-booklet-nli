"""Replay both quote selectors on saved Task A predictions without model calls."""
import argparse
from functools import lru_cache
import json
from pathlib import Path

from voting_nli.cases import read_booklet
from voting_nli.nli.classifier import _include_evidence_excerpts, _summary_evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--pages", type=Path, required=True, help="Original model-selected page predictions.")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    cases = {case["id"]: case for case in map(json.loads, args.cases.read_text().splitlines())}
    booklet = lru_cache(maxsize=None)(read_booklet)
    with (
        args.pages.open() as predictions,
        (args.output_dir / "before.jsonl").open("w") as before,
        (args.output_dir / "after.jsonl").open("w") as after,
    ):
        for raw in map(json.loads, predictions):
            case = cases.get(raw["id"])
            if case is None or "booklet" not in case:
                continue
            passages = booklet(args.cases.parent / case["booklet"]["path"]).passages
            for quote in raw["evidence"]:
                if not any(p.page == quote["page"] and p.text == quote["text"] for p in passages):
                    raise ValueError(f"Expected a complete source passage for {raw['id']}")
            claim = case["claim"]["text"]
            previous = _include_evidence_excerpts(raw["evidence"], claim)
            current = _summary_evidence(passages, case.get("vote"), claim, previous, source_fallback=False)
            for stream, evidence in ((before, previous), (after, current)):
                print(json.dumps({**raw, "evidence": evidence}, ensure_ascii=False), file=stream)


if __name__ == "__main__":
    main()
