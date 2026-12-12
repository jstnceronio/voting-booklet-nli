# Proposal-scoped evidence for Task A

Scoped mode is the default for batch and single-PDF checks. A single-PDF check needs `--vote` with the proposal title as printed in the source language.

```sh
uv run voting-nli --booklet-mode scoped --input cases.jsonl --output predictions.jsonl
```

Scoped mode first obtains the usual verdict and evidence. Apertus then examines
numbered excerpts from the named proposal. The original version required
agreement before the merge and reserved up to two slots for scoped citations.
The current CLI verifies disagreements against the quoted excerpts, ranks all
citation candidates, and falls back to printed headings when bookmarks do not
identify the proposal. The
[current pipeline benchmark](../evidence-pipeline/README.md) measures those
changes separately.

| Sample | Baseline Hit@5 | Scoped Hit@5 | Scoped + named-section experiment | Baseline / scoped macro-F1 |
|---|---:|---:|---:|---:|
| Earlier confirmation set, used to choose the merge rule | 12/18 | 14/18 | — | 0.793 / 0.793 |
| First fresh 36-case set, later used to diagnose named sections | 14/24 | 18/24 | 20/24 | 0.859 / 0.859 |
| Independent 36-case confirmation | 17/24 | 17/24 | 17/24 | 0.747 / 0.747 |

The two fresh samples used seeds 20261217 and 20261218 with four public v1.1 rows per claim language and gold label. Sampling excluded previously sampled IDs and duplicate claim or reference strings. Booklets can recur. All 36 cases per sample returned a baseline prediction. The scoped comparison holds those verdicts fixed and combines saved outputs from a separate scoped model pass. Mean reported input tokens in the first replay rose from 55,193 to 62,728 per case. The probe also ran on neutral cases. The CLI skips the scope call for those cases.

The named-section experiment separately checked legal text and committee arguments when named in a claim. It allowed a legal-text verdict override only when a second classification on its copied excerpts agreed. It corrected two recommendation cases on the first sample and achieved 0.916 macro-F1 there. The second sample gave the same scores as the baseline. The experiment remains outside the CLI. The 83.3% on the first sample is diagnostic because those misses informed the rule. The independent confirmation did not establish 80%.

## Re-score the saved comparison

The archive contains the official scorer inputs and output, along with the two prediction files. Re-scoring uses scikit-learn and rapidfuzz and does not call the model.

```sh
unzip evaluation/scoped-evidence/results.zip -d runs/scoped-replay
sample=runs/scoped-replay/confirmation
curl -fsSL https://gitlab.com/ifsoftware/hackapertus-starter/-/raw/main/evaluate.py -o "$sample/evaluate.py"
for variant in nearby preserve named-combined; do
  .venv/bin/python "$sample/evaluate.py" --cases "$sample/cases.jsonl" \
    --expected "$sample/expected-labels.jsonl" --predictions "$sample/$variant.jsonl"
done
```
