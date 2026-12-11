"""Summarize paired official Hit@5 and validate unchanged labels and request metrics."""
import json
from pathlib import Path
from evaluate import quotes_of, quote_matches, MAX_QUOTE_CHARS

out = Path(__file__).resolve().parent
def records(name):
    return {r["id"]:r for r in map(json.loads,(out / name).read_text().splitlines())}

cases = records("cases.jsonl")
gold = records("expected-labels.jsonl")
pages = records("pages.jsonl")
excerpts = records("excerpts.jsonl")
assert cases.keys() == gold.keys() and pages.keys() == excerpts.keys()
rows = []
for key, g in gold.items():
    a, b = pages.get(key, {}), excerpts.get(key, {})
    assert a.get("metrics") == b.get("metrics") and a.get("label") == b.get("label")
    if g["label"] == 1:
        continue
    case = cases[key]
    def hit(prediction):
        return any(quote_matches(q, g["reference"], 90, MAX_QUOTE_CHARS) for q in quotes_of(prediction))
    rows.append({"id": key, "source": case["booklet"]["language"], "claim":case["claim"]["language"],
                 "pages":hit(a),"excerpts":hit(b)})
for field, key in [("pages","pages"),("excerpts","excerpts")]:
    official=json.loads((out / f"{key}-scores.json").read_text())["tasks"]["A"]["evidence"]
    assert sum(r[field] for r in rows)==official["found"] and len(rows)==official["cases"]
(out/"paired-hits.json").write_text(json.dumps(rows,indent=2))
for name,group in [("all",rows),("same",[r for r in rows if r["source"]==r["claim"]]),
                   ("cross",[r for r in rows if r["source"]!=r["claim"]])]:
    print(name,len(group),sum(r["pages"] for r in group),sum(r["excerpts"] for r in group))
print("changed",[(r["id"],r["pages"],r["excerpts"]) for r in rows if r["pages"]!=r["excerpts"]])
