"""Measure paired evidence changes with the evaluator's existing quote-matching rule."""

from collections import Counter
from statistics import mean

from voting_nli.evaluation.evaluate import MAX_QUOTE_CHARS, quote_matches, quotes_of


def _hit(quotes: list[str], reference: str) -> bool:
    return any(quote_matches(quote, reference, 90, MAX_QUOTE_CHARS) for quote in quotes)


def compare_evidence(
    cases: list[dict], gold: list[dict], before: dict[str, dict],
    after: dict[str, dict], traces: dict[str, dict],
) -> dict:
    if before.keys() != after.keys() or any(
        (old["label"], old["label_name"]) != (after[case_id]["label"], after[case_id]["label_name"])
        for case_id, old in before.items()
    ):
        raise ValueError("Paired evidence comparison requires identical verdicts and missing IDs.")

    booklet_cases = {case["id"]: case for case in cases if "booklet" in case}
    outcomes = {"gained": [], "lost": []}
    strata = {"same_language": Counter(), "cross_language": Counter()}
    retrieval_cases = retrieval_hits = eligible = before_hits = after_hits = 0
    for row in gold:
        case_id = row["id"]
        reference = row.get("reference")
        if case_id not in booklet_cases or row["label"] == 1 or not reference:
            continue
        eligible += 1
        original = before.get(case_id, {})
        first = _hit(quotes_of(original), reference)
        second = _hit(quotes_of(after.get(case_id, {})), reference)
        before_hits += first
        after_hits += second
        if first != second:
            outcomes["gained" if second else "lost"].append(case_id)
        case = booklet_cases[case_id]
        group = "same_language" if case["booklet"].get("language") == case["claim"].get("language") else "cross_language"
        strata[group].update({"cases": 1, "baseline_hits": int(first), "rag_hits": int(second)})
        if original.get("label") in (0, 2):
            retrieval_cases += 1
            candidates = traces.get(case_id, {}).get("candidates", [])
            retrieval_hits += _hit([candidate["text"] for candidate in candidates], reference)

    quantities = {}
    for key in ("input_tokens", "output_tokens"):
        values = [trace["usage"][key] for trace in traces.values() if trace.get("usage", {}).get(key) is not None]
        quantities[key] = {"total": sum(values), "reported_calls": len(values)}
    for key in ("retrieval_ms", "selection_ms"):
        values = [trace[key] for trace in traces.values() if key in trace]
        quantities[key] = {"mean": mean(values) if values else None, "cases": len(values)}

    return {
        "eligible_task_a_cases": eligible,
        "baseline_hits": before_hits, "rag_hits": after_hits,
        "changes": outcomes, "language_groups": {key: dict(rows) for key, rows in strata.items()},
        "recall_at_20": {
            "hits": retrieval_hits, "cases": retrieval_cases,
            "score": retrieval_hits / retrieval_cases if retrieval_cases else None,
        },
        "selection_statuses": dict(Counter(trace["status"] for trace in traces.values())),
        "additional_usage": quantities,
    }
