"""Compare complete paired Task A outputs. No model calls or gold data during inference."""
import argparse
from collections import Counter
from functools import cache
import json
from pathlib import Path
from statistics import mean

from voting_nli.evaluation.evaluate import (
    LABELS, MAX_QUOTE_CHARS, label_of, macro_f1, quote_matches, quotes_of, read_jsonl,
)


def indexed(path):
    rows = read_jsonl(path)
    result = {row["id"]: row for row in rows}
    if len(result) != len(rows):
        raise ValueError(f"Duplicate IDs in {path}")
    return result


@cache
def hit(quotes, reference):
    return any(quote_matches(q, reference, 90, MAX_QUOTE_CHARS) for q in quotes)


def summarize(ids, gold, predictions, hits):
    pairs = [(gold[i]["label"], predictions[i]["label"]) for i in ids]
    score, classes = macro_f1(pairs)
    eligible = [i for i in ids if i in hits]
    return {
        "cases": len(ids), "correct": sum(g == p for g, p in pairs),
        "accuracy": mean(g == p for g, p in pairs), "macro_f1": score, "classes": classes,
        "confusion": [[pairs.count((g, p)) for p in range(3)] for g in range(3)],
        "hits": sum(hits[i] for i in eligible), "eligible": len(eligible),
        "hit_at_5": mean(hits[i] for i in eligible) if eligible else None,
    }


def transitions(traces, gold):
    counts = Counter()
    for i, row in traces.items():
        label = gold[i]["label"]
        start, end = row["pre_scoped_label"], row["final_label"]
        if row["scoped_label"] is None:
            counts["scope_unavailable"] += 1
        if (start, row["scoped_label"]) == (2, 1):
            counts["disputed_contradictions"] += 1
            if row["reason"] in {"retained", "neutral_review"}:
                counts["reviews"] += 1
                counts["inconclusive_reviews"] += row["verification_label"] is None
        if row["initial_label"] == 2 and label == 1:
            counts["initial_false_contradictions"] += 1
        if label == 1 and (start == 2 or end == 2):
            action = "preserved" if start == end else "introduced" if end == 2 else "removed"
            counts[f"false_contradictions_{action}"] += 1
        if start != end:
            counts["corrections"] += end == label
            counts["regressions"] += start == label
    return dict(counts)


def compare(baseline, variants):
    cases = indexed(baseline / "cases.jsonl")
    gold = indexed(baseline / "expected-labels.jsonl")
    if cases.keys() != gold.keys() or not all("booklet" in c for c in cases.values()):
        raise ValueError("Expected matching Task A inputs")
    groups = {lang: [i for i, c in cases.items() if c["claim"]["language"] == lang]
              for lang in ("de", "fr", "it")}
    groups["cross_language"] = [i for i, c in cases.items() if c["claim"]["language"] != c["booklet"]["language"]]
    output = {}
    previous = {}
    baseline_hits = {}
    for key, folder in [("A", baseline), *variants.items()]:
        if indexed(folder / "cases.jsonl") != cases or indexed(folder / "expected-labels.jsonl") != gold:
            raise ValueError(f"Mismatched inputs in {folder}")
        predictions = indexed(folder / "predictions.jsonl")
        if cases.keys() != predictions.keys() or any(label_of(p)[1] for p in predictions.values()):
            raise ValueError(f"Missing or invalid predictions in {folder}")
        hits = {i: hit(tuple(quotes_of(predictions[i])), g["reference"])
                for i, g in gold.items() if g["label"] != 1 and g.get("reference")}
        report = summarize(cases, gold, predictions, hits)
        report["groups"] = {k: summarize(ids, gold, predictions, hits) for k, ids in groups.items() if ids}
        report["usage"] = {}
        for metric in ("input_tokens", "output_tokens", "inference_time_ms"):
            values = [p["metrics"][metric] for p in predictions.values() if p["metrics"].get(metric) is not None]
            report["usage"][metric] = {"reported": len(values), "mean": mean(values) if values else None}
        if (folder / "traces.jsonl").exists():
            traces = indexed(folder / "traces.jsonl")
            if traces.keys() != cases.keys() or any(t["final_label"] != predictions[i]["label"] for i,t in traces.items()):
                raise ValueError(f"Bad trace alignment in {folder}")
            report["scoped_transitions"] = transitions(traces, gold)
        if previous:
            scoped = indexed(folder / "baseline-predictions.jsonl")
            if scoped.keys() != predictions.keys() or any(
                scoped[i]["label"] != predictions[i]["label"] for i in predictions
            ):
                raise ValueError(f"Post-verdict RAG changed coverage or verdicts in {folder}")
            gained = [i for i in hits if hits[i] and not baseline_hits[i]]
            losses = {}
            for i in hits:
                if not baseline_hits[i] or hits[i]:
                    continue
                if predictions[i]["label"] == 1:
                    stage = "neutral_without_quotes"
                elif hit(tuple(quotes_of(scoped[i])), gold[i]["reference"]):
                    stage = "lost_at_final_selection"
                else:
                    stage = "already_missing_before_selection"
                losses[i] = stage
            report["evidence_changes"] = {"gained": gained, "lost": losses}
            report["changed"] = [
                {"id": i, "gold": gold[i]["label"], "before": previous[i]["label"], "after": p["label"]}
                for i, p in predictions.items() if p["label"] != previous[i]["label"]
            ]
            report["checks"] = {
                "improved_macro_f1": report["macro_f1"] > output["A"]["macro_f1"],
                "entailment_recall": report["classes"][LABELS[0]]["recall"] >= .89,
                "contradiction_recall": report["classes"][LABELS[2]]["recall"] >= .92,
                "hit_at_5": report["hit_at_5"] is not None and report["hit_at_5"] >= .85,
            }
        else:
            previous = predictions
            baseline_hits = hits
        output[key] = report
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path, help="Directory containing post-RAG baseline files")
    parser.add_argument("runs", nargs="+", help="Name=directory for each independent result")
    args = parser.parse_args()
    runs = {}
    for pair in args.runs:
        key, sep, directory = pair.partition("=")
        if not sep or not key or key in runs or key == "A":
            parser.error("Use a unique name other than A for each comparison")
        runs[key] = Path(directory)
    print(json.dumps(compare(args.baseline, runs), indent=2))
