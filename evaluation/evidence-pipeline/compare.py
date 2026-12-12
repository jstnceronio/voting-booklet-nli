"""Benchmark the scoped-evidence changes on frozen Task A cases."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import json
from pathlib import Path

from voting_nli.cases import Passage, load_cases
from voting_nli.model import Model
from voting_nli.nli.classifier import Classifier, LABEL_NAMES, _sum_metrics
from voting_nli.nli.scoped import printed_proposal_pages, proposal_pages


def candidate(classifier, case):
    pages = proposal_pages(case.outline, case.vote) if case.vote else set()
    used_print = not pages
    if used_print and case.vote:
        pages = printed_proposal_pages(case.passages, case.vote)
    label, evidence, usage = classifier._scoped_candidate(case.passages, case.claim, case.vote, pages)
    return {"label": label, "evidence": [(asdict(p), text) for p, text in evidence],
            "metrics": usage, "printed_scope": bool(pages and used_print)}


def add_metrics(row, usage):
    if usage is not None:
        row["metrics"] = _sum_metrics(row["metrics"], usage)


def merge_previous_quotes(baseline: list[dict], scoped: list[dict], limit: int) -> list[dict]:
    """Preserve the first two quotes and at least one quote from each original page."""
    seen_pages = {quote["page"] for quote in baseline[:2]}
    redundant = []
    for index, quote in enumerate(baseline[2:], start=2):
        if quote["page"] in seen_pages:
            redundant.append(index)
        seen_pages.add(quote["page"])
    free = limit - len(baseline)
    additions = [quote for quote in scoped if quote not in baseline][:min(2, free + len(redundant))]
    replacements = max(0, len(additions) - free)
    dropped = set(redundant[len(redundant) - replacements:])
    return [quote for index, quote in enumerate(baseline) if index not in dropped] + additions


def predict(case, original, probe, verification, variant):
    row = {**original}
    if variant == "baseline":
        return row
    if (variant in {"previous-scoped", "rank"} and original["label"] == 1) or (
        probe["printed_scope"] and variant != "all"
    ):
        return row
    add_metrics(row, probe["metrics"])
    label = probe["label"]
    if label is None or label == 1:
        return row
    selected = [(Passage(**p), quote) for p, quote in probe["evidence"]]
    evidence = original["evidence"]
    if label != original["label"]:
        if variant not in {"verify", "both", "all"}:
            return row
        add_metrics(row, verification["metrics"])
        if verification["label"] != label:
            return row
        row.update(label=label, label_name=LABEL_NAMES[label])
        evidence = []
    if not evidence or variant in {"rank", "both", "all"}:
        row["evidence"] = Classifier._rank_scoped_evidence(evidence, selected, case.claim)
    else:
        scoped = [{"page": p.page, "text": text} for p, text in selected]
        for p, _ in selected:
            quote = {"page": p.page, "text": p.text}
            if quote not in scoped:
                scoped.append(quote)
        row["evidence"] = merge_previous_quotes(evidence, scoped[:5], 5)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sample", type=Path)
    parser.add_argument("step", choices=("candidates", "verify", "replay"))
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    root = args.sample
    cases = load_cases(root / "cases.jsonl", root / "all.jsonl")
    saved = root / "candidates"
    saved.mkdir(exist_ok=True)
    if args.step == "candidates":
        classifier = Classifier(Model())
        def run(case):
            path = saved / f"{case.case_id}.json"
            if not path.exists():
                path.write_text(json.dumps(candidate(classifier, case), ensure_ascii=False) + "\n")
                print(case.case_id, flush=True)
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(run, cases))
        return

    original = {r["id"]: r for r in map(json.loads, (root / "nearby.jsonl").read_text().splitlines())}
    probes = {case.case_id: json.loads((saved / f"{case.case_id}.json").read_text()) for case in cases}

    def verify(case):
        row, probe = original.get(case.case_id), probes[case.case_id]
        if row is None or probe["label"] in (row["label"], 1, None):
            return case.case_id, {"label": None, "metrics": None}
        evidence = [(Passage(**p), quote) for p, quote in probe["evidence"]]
        label, usage = classifier._verify_scoped_disagreement(evidence, case.claim, case.vote)
        print(case.case_id, row["label"], probe["label"], label, flush=True)
        return case.case_id, {"label": label, "metrics": usage}

    verification_file = root / "verifications.json"
    if args.step == "verify":
        classifier = Classifier(Model())
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            verifications = dict(pool.map(verify, cases))
        verification_file.write_text(json.dumps(verifications, indent=2) + "\n")
    else:
        verifications = json.loads(verification_file.read_text())
    for variant in ("baseline", "previous-scoped", "verify", "rank", "both", "all"):
        with (root / f"{variant}.jsonl").open("w") as out:
            for case in cases:
                case_id = case.case_id
                if case_id in original:
                    row = predict(case, original[case_id], probes[case_id], verifications[case_id], variant)
                    print(json.dumps(row, ensure_ascii=False), file=out)


if __name__ == "__main__":
    main()
