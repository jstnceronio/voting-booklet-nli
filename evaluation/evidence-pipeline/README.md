# Scoped evidence pipeline for Task A

Scoped mode is the default for standalone booklet checks. It uses a proposal-specific pass after the full-booklet prediction when the proposal can be identified. Single-PDF checks take `--vote "Proposal title"` with the title in the source language. The original separate baseline is available in the saved benchmark outputs.

The scoped pipeline verifies a competing non-neutral verdict with a quote-only check. It keeps the original verdict unless the check confirms the proposed verdict. If the verdict changes, it returns the excerpts that were checked. When the verdict already agrees, the pipeline ranks all candidate excerpts against the claim and protects the two highest-ranked original citations plus one citation per original page. If the PDF has no matching outline entry, it can identify the proposal by its exact printed title and bound the search using the adjacent proposal headings.

## Paired results

| Variant | Hit@5 | Task A macro-F1 | Input tokens per case |
|---|---:|---:|---:|
| Separate baseline | 17/24 (70.8%) | 0.696 | 59,144 |
| Previous scoped pipeline | 18/24 (75.0%) | 0.696 | 63,910 |
| Previous scoped + disagreement verification | 18/24 (75.0%) | 0.745 | 65,851 |
| Previous scoped + citation ranking | 18/24 (75.0%) | 0.696 | 63,910 |
| Verification and ranking | 18/24 (75.0%) | 0.745 | 65,851 |
| Verification, ranking and printed headings | 19/24 (79.2%) | 0.701 | 68,205 |

The frozen sample contains 36 fresh public v1.1 Task A cases with four per claim language and gold label, seed 20261219. Sampling excluded previously evaluated IDs and duplicate claim and reference text. All cases received baseline predictions. The scorer evaluates Hit@5 on the 24 gold entailment and contradiction cases. Variants reuse the same measured baseline predictions, scoped responses, and verification results where the corresponding stage runs. Reported usage is the sum of applicable model calls divided by the 36 input cases. Input tokens for the combined pipeline rose 15.3% over separate mode. The printed-heading fallback was used on eight cases. Ranking made no additional model calls and produced the same hits on this sample.

The combined changes gained three hits and lost one. Verification corrected several attribution or stance errors, but also accepted false contradictions for some unrelated claims. Two of those false contradictions came through the printed-heading fallback. A corrected verdict can still lose Hit@5 if the new support differs from the benchmark's reference passage, as happened on a formal voting recommendation. One additional hit would be needed to reach 80% on this sample.

## Re-score the saved results

The archive contains the frozen cases, expected labels, predictions, official scorer outputs, and the scoped and verification responses. Re-scoring needs the starter evaluator, scikit-learn and rapidfuzz. It sends no model requests.

```sh
unzip evaluation/evidence-pipeline/results.zip -d runs/pipeline-replay
sample=runs/pipeline-replay
curl -fsSL https://gitlab.com/ifsoftware/hackapertus-starter/-/raw/main/evaluate.py -o "$sample/evaluate.py"
for variant in baseline previous-scoped verify rank both all; do
  .venv/bin/python "$sample/evaluate.py" --cases "$sample/cases.jsonl" \
    --expected "$sample/expected-labels.jsonl" --predictions "$sample/$variant.jsonl"
done
```

To regenerate the variant files from saved candidates, download the booklet PDFs using the archived `booklets.json` with `evaluation/heldout-v1.1/download.py`, and run `PYTHONPATH=src .venv/bin/python evaluation/evidence-pipeline/compare.py "$sample" replay`.
