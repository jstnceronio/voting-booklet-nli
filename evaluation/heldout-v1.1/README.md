# Held-out booklet evidence and verification timing

The evidence experiment uses 36 public v1.1 Task A cases, four per claim language (German, French, Italian) and gold label. The ordered IDs and seed are in [sample.json](sample.json). Sampling excluded 128 row IDs found in earlier benchmark logs or predictions, along with exact case-folded claim or reference strings from those rows and duplicates within the sample. Booklets can recur across splits. This tests new rows, including previously unseen claim and reference text. It does not establish performance on unseen booklets.

The classifier ran once per case with its ordinary prompts. The comparison captures the model-selected page passages immediately before excerpt formatting. Both predictions share labels, ranked source passages and model usage. The second prediction applies the production excerpt selector to those passages. The official scorer evaluates evidence for the 24 gold entailment or contradiction cases, including missing predictions as misses. Fourteen of those cases have different source and claim languages.

The timing experiment uses the first four factual claims of one saved German Civil Service Act round. Both configurations receive the same turns, claims, official PDF and model. The timer encloses the production verification round, including extraction of cited evidence by the model, grounding checks and checkpoint writes. PDF parsing, initial dialogue claim extraction and construction of the model client are outside the timer. A serial run precedes a four-worker run. The held-out batch starts after both measurements. This is a single live pair; endpoint load, retries, warm connections and generated responses can affect time.

## Held-out evidence results

All 36 cases produced a prediction. Task A macro-F1 was **0.8286**, and 30 of 36 labels were correct (83.3%) with either format.

| Eligible cases | Page passages, Hit@5 | With excerpts, Hit@5 |
| --- | ---: | ---: |
| All | 10/24 (41.7%) | 11/24 (45.8%) |
| Same source and claim language | 6/10 | 7/10 |
| Different source and claim language | 4/14 | 4/14 |

Excerpt selection gained one hit and lost none, a **4.2 percentage-point** improvement using the same model responses. The additional hit came from a page 5 excerpt in Italian case `v1.1-row-1403-A`. Hit@5 measures overlap with the benchmark reference passage. The development-set improvement was 15 points (30/60 to 39/60). The held-out result gives limited evidence for the size of the gain.

[Page scores](pages-scores.json) · [Excerpt scores](excerpts-scores.json) · [Paired outcomes by case](paired-hits.json)

## Verification timing

| Workers | Wall time | Input tokens | Output tokens | Entailed verdicts |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 122.45 s | 129,705 | 8,109 | 4/4 |
| 4 | 165.10 s | 128,328 | 14,280 | 4/4 |

Four workers took 42.64 s longer (+34.8%) in this pair. Claim c004 alone took about 165 s in the parallel run versus about 77 s serially. The selected evidence pages also differed for three claims. The results show matching verdicts and variable model work. They do not establish a general latency advantage for either configuration. A preliminary serial attempt with a shorter experimental timeout failed and is excluded from both columns. The completed pair used the application's ordinary request settings.

Raw per-claim records are in [round-1.json](round-1.json) and [round-4.json](round-4.json). [worker-results.json](worker-results.json) contains measured wall times and token totals.

## Reproduce

From the repository root, copy this directory into a fresh run directory before running a new experiment. Supply the usual NLI credentials for live inference. The starter evaluator also needs rapidfuzz and scikit-learn.

```sh
bench=runs/heldout-reproduction
mkdir "$bench"
cp evaluation/heldout-v1.1/* "$bench/"
curl -fsSL https://gitlab.com/ifsoftware/hackapertus-starter/-/raw/main/evaluate.py -o "$bench/evaluate.py"
.venv/bin/python "$bench/download.py"
PYTHONPATH=src .venv/bin/python "$bench/compare_workers.py"
PYTHONPATH=src .venv/bin/python "$bench/infer.py"
for variant in pages excerpts; do
  .venv/bin/python "$bench/evaluate.py" --cases "$bench/cases.jsonl" \
    --expected "$bench/expected-labels.jsonl" --predictions "$bench/$variant.jsonl" \
    --json "$bench/$variant-scores.json"
done
.venv/bin/python "$bench/analyze.py"
```

To reproduce only the scores from the saved predictions, run the evaluator and analysis commands without downloading the PDFs or running inference. The model sees the claim, vote and booklet. Gold labels and reference passages are used only in sampling and scoring.

The scorer used here has SHA-256 `c96ad66334021aeb5636b113ed0f060ccfcbd2f0074c9fd37f1524f98290bd8b`. The public dataset snapshot hash is in the sample manifest. The application revision at measurement was `ff7fa17`.
