# Summary evidence for booklet NLI

On 36 fresh Task A cases, matching a claim to the named proposal’s summary increased official Hit@5 from 9/24 to 11/24 (+8.3 percentage points). Both selectors used the same model responses, labels and token counts. Macro-F1 on these cases was 0.772. The scorer includes missing responses in its denominators.

| Sample | Predictions / cases | Previous Hit@5 | With summary retrieval | Hits gained / lost |
| --- | ---: | ---: | ---: | ---: |
| Development, used to choose the rule | 86/90 | 39/60 | 45/60 | 6 / 0 |
| Previous holdout, used to diagnose misses | 36/36 | 11/24 | 14/24 | 3 / 0 |
| Fresh balanced sample | 34/36 | 9/24 | 11/24 | 2 / 0 |
| Fresh sample restricted to summary claims | 17/18 | 0/18 | 7/18 | 7 / 0 |

## Method

The baseline is the existing page-plus-excerpt selector. For a claim explicitly mentioning the summary in German, French or Italian, the new rule looks for a single summary heading followed by the supplied source-language proposal title. It ranks verbatim paragraphs using character-trigram overlap with the claim and with the model’s top source passage. A shared number lowers the minimum claim overlap. A matching paragraph can occupy one of five slots. The first four existing quotations keep their order. The method relies on the PDF’s extracted headings, paragraph boundaries and unambiguous proposal title.

The general sample used four cases per claim language and gold label (seed 20261212). The focused sample used three cases per language and non-neutral gold label (seed 20261213). Selection used public v1.1 rows with local booklet PDFs, excluding previously sampled IDs and exact case-folded claim or reference text. The focused sample also excluded the general sample. The test covers fresh rows from known booklets. Pooling the two fresh samples would overweight summary claims. All comparisons used the unmodified official scorer and included failures in both conditions.

## Citation checks

The two newly recovered general-sample hits cite the nationwide 10% non-profit housing requirement and the booklet’s explicit statement that an initiative covers bodily and mental integrity more broadly than vaccination. On the focused sample, the additional evidence included the actual ten-year deadline for an environmental initiative and the condition that a nursing counterproposal takes effect if the initiative is rejected. All added quotations retain their original wording and PDF page. Case 1196 still received the wrong verdict even though its evidence overlapped the gold passage. Case 877 from the diagnostic sample gained a paragraph about the right proposal that did not establish the claim about signatories. Hit@5 measures reference overlap and cannot establish citation sufficiency on its own.

The manifests list all sampled IDs and missing responses. The before and after score files are direct outputs from the starter evaluator. Each changed-quotes file records the claim, quote, page, verdict and evidence outcome. [General sample](fresh/changed-quotes.json) · [Summary claims](focused/changed-quotes.json)

## Reproduce a paired comparison

From the project root, unpack the saved original page predictions and scoring inputs into a fresh directory. The archive covers the development, fresh and focused samples. The earlier diagnostic sample is in the adjacent heldout-v1.1 directory. Replaying needs the source PDFs and no model credentials.

```sh
unzip evaluation/summary-evidence/replay-inputs.zip -d runs/summary-reproduction
d=runs/summary-reproduction/fresh
cp evaluation/heldout-v1.1/download.py "$d/download.py"
.venv/bin/python "$d/download.py"
PYTHONPATH=src .venv/bin/python evaluation/summary-evidence/replay.py \
  --cases "$d/cases.jsonl" --pages "$d/pages.jsonl" --output-dir "$d"
curl -fsSL https://gitlab.com/ifsoftware/hackapertus-starter/-/raw/main/evaluate.py -o "$d/evaluate.py"
for variant in before after; do
  .venv/bin/python "$d/evaluate.py" --cases "$d/cases.jsonl" \
    --expected "$d/expected-labels.jsonl" --predictions "$d/$variant.jsonl" \
    --json "$d/$variant-scores.json"
done
```

The scorer used for the recorded results has SHA-256 `c96ad66334021aeb5636b113ed0f060ccfcbd2f0074c9fd37f1524f98290bd8b`.
