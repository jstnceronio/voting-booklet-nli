"""Compare booklet evidence with and without the nearby excerpt on saved predictions."""
import argparse
import json
from pathlib import Path

from voting_nli.cases import load_cases
from voting_nli.nli.classifier import _include_evidence_excerpts, _include_nearby_excerpt, _summary_evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sample", type=Path, help="Directory with cases.jsonl and page-only predictions in pages.jsonl")
    args = parser.parse_args()
    sample = args.sample
    cases = {case.case_id: case for case in load_cases(sample / "cases.jsonl", sample / "nearby.jsonl")}
    with (
        (sample / "pages.jsonl").open() as predictions,
        (sample / "baseline.jsonl").open("w") as baseline,
        (sample / "nearby.jsonl").open("w") as nearby,
    ):
        for row in map(json.loads, predictions):
            case = cases.get(row["id"])
            if case is None or case.passages is None:
                continue
            evidence = _include_evidence_excerpts(row["evidence"], case.claim)
            previous = _summary_evidence(case.passages, case.vote, case.claim, evidence, source_fallback=False)
            current = _summary_evidence(case.passages, case.vote, case.claim, evidence)
            current = _include_nearby_excerpt(case.passages, case.claim, current)
            assert current[:min(4, len(previous))] == previous[:4] and len(current) <= 5
            for quote in current:
                assert any(p.page == quote["page"] and quote["text"] in p.text for p in case.passages)
            for stream, evidence in ((baseline, previous), (nearby, current)):
                print(json.dumps({**row, "evidence": evidence}, ensure_ascii=False), file=stream)


if __name__ == "__main__":
    main()
