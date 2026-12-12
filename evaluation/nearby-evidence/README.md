# Nearby excerpts for Task A

Task A now checks for a second version of the cited wording when a claim explicitly names the summary. If the existing claim-to-summary rule finds no match, the checker can match a sentence in the uniquely identified proposal summary against the model's top source quotations. It uses the original summary paragraph as the fifth quote and keeps the first four. Matching source text to source text helps when the claim is in another language.

The checker can also append one sentence or paragraph from a cited page or within two pages of it when there is room. It ranks candidates by normalized character-trigram overlap with the claim. Both changes reuse the same Apertus responses, verdicts and model token counts.

| Sample | Previous Hit@5 | Updated Hit@5 |
|---|---:|---:|
| Development replay | 45/60 | 50/60 |
| Earlier general sample | 11/24 | 13/24 |
| Earlier summary-only sample | 7/18 | 13/18 |
| New diagnostic sample | 12/18 | 13/18 |
| Fresh confirmation | 11/18 | 12/18 |

We used the development replays and the diagnostic set to choose the rules. The confirmation set has 27 public v1.1 cases, three per claim language and gold label, sampled with seed 20261216 from rows whose PDFs were available locally. It excludes prior sampled IDs and exact case-folded claim or reference strings. Booklets can recur. One of the 27 responses was missing and counted as wrong in both variants. Confirmation macro-F1 was 0.793 with either selector. There were no lost hits across the listed comparisons.

In the diagnostic set, the rule recovered the Italian summary's explicit statement that general civic service would double recruitment for a French claim saying it would not. In the confirmation set, the added French summary paragraph matched the reference for a German claim about police powers. The verdict in that case remained wrong. Hit@5 measures reference overlap, and the increase represents one additional confirmation case.

## Reproduction

Unpack the fresh confirmation sample into a new run directory. The archive contains the cases, gold labels, booklet URLs, page-only predictions and saved scorer outputs. Replay needs the source PDFs and the starter evaluator with scikit-learn and rapidfuzz. It makes no model requests.

```sh
unzip evaluation/nearby-evidence/holdout.zip -d runs/nearby-replay
sample=runs/nearby-replay
cp evaluation/heldout-v1.1/download.py "$sample/download.py"
.venv/bin/python "$sample/download.py"
curl -fsSL https://gitlab.com/ifsoftware/hackapertus-starter/-/raw/main/evaluate.py -o "$sample/evaluate.py"
PYTHONPATH=src .venv/bin/python evaluation/nearby-evidence/replay.py "$sample"
for variant in baseline nearby; do
  .venv/bin/python "$sample/evaluate.py" --cases "$sample/cases.jsonl" \
    --expected "$sample/expected-labels.jsonl" --predictions "$sample/$variant.jsonl"
done
```

The starter scorer used for these results has SHA-256 `c96ad66334021aeb5636b113ed0f060ccfcbd2f0074c9fd37f1524f98290bd8b`.
