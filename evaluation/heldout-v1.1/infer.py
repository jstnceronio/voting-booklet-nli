"""Capture page-only predictions once and apply the current excerpt selector offline."""
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from unittest.mock import patch

from voting_nli.cases import load_cases
from voting_nli.model import Model
from voting_nli.nli import Classifier, LABEL_NAMES
from voting_nli.nli.classifier import _include_evidence_excerpts as excerpts

out = Path(__file__).resolve().parent
cases = load_cases(out / "cases.jsonl", out / "pages.jsonl")
classifier = Classifier(Model())
saved = out / "responses"
saved.mkdir(exist_ok=True)

def predict(case):
    dest = saved / (case.case_id + ".json")
    if dest.exists():
        return
    label, quotes, metrics = classifier.classify_with_evidence(case.reference, case.claim, case.vote, case.passages)
    row = dict(id=case.case_id, label=label, label_name=LABEL_NAMES[label], evidence=quotes, metrics=metrics)
    temp = dest.with_suffix(".tmp")
    temp.write_text(json.dumps(row, ensure_ascii=False))
    temp.replace(dest)

# Bypass only final deterministic quote formatting during this single inference pass.
with (
    patch("voting_nli.nli.classifier._include_evidence_excerpts", side_effect=lambda pages, claim: pages),
    patch("voting_nli.nli.classifier._summary_evidence", new=lambda passages, vote, claim, pages: pages, create=True),
    patch("voting_nli.nli.classifier._include_nearby_excerpt", new=lambda passages, claim, pages: pages),
):
    with ThreadPoolExecutor(max_workers=6) as pool:
        pending = {pool.submit(predict, c): c.case_id for c in cases}
        for future in as_completed(pending):
            try:
                future.result()
                print("Complete", pending[future], flush=True)
            except Exception as exc:
                print("Failed", pending[future], type(exc).__name__, flush=True)

with (out / "pages.jsonl").open("w") as baseline, (out / "excerpts.jsonl").open("w") as improved:
    for case in cases:
        dest = saved / (case.case_id + ".json")
        if not dest.is_file():
            continue
        row = json.loads(dest.read_text())
        print(json.dumps(row, ensure_ascii=False), file=baseline)
        original = row["evidence"]
        row["evidence"] = excerpts(original, case.claim)
        assert all(any(q["page"] == p["page"] and q["text"] in p["text"] for p in original) for q in row["evidence"])
        print(json.dumps(row, ensure_ascii=False), file=improved)
