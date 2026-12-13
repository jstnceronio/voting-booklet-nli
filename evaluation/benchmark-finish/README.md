# Stage 1 benchmark evidence

The public v1.1 inputs include a case file and a separate gold file. Use the
case file for inference and the gold file for the official scoring command.
The two archives contain public dataset text, saved predictions, scores, and
the inputs needed to reproduce the scores without an API call.

## Release results

| Task | Baseline | Candidate | Missing predictions |
| --- | ---: | ---: | ---: |
| A Macro-F1 | 0.7211 | 0.7211 | 0 / 89 in both |
| A Hit@5 | 48 / 60 | 51 / 60 | Same verdicts |
| B Macro-F1 | 0.6937 | 0.8356 | 0 / 89 in both |

The public confirmation uses 89 unique claims across all nine language pairs.
Its label counts are 30 entailment, 29 neutral and 30 contradiction. We
excluded 607 previously evaluated rows and duplicate claims and passages
against the prior artifacts. Only 29 distinct, previously unused neutral claims
had a previously unused reference. The 29 neutral rows use 17 distinct
references within the confirmation sample. All non-neutral references are
distinct. These are public benchmark results. The examiners' unseen
evaluation runs separately.

Task A gains were manually checked against the original PDF. The guarded
selector is available through the existing evidence search in the web UI and
the optional batch flag `--evidence-rag`. To reproduce that batch configuration,
install the retrieval dependencies described in the project README and run
`voting-nli --input cases.jsonl --output predictions.jsonl --evidence-rag`.
The Task B prompt is used by the standard batch CLI.

## Historical comparisons

`historical-results.zip` contains the 300-case mixed scoped baseline, the
evidence replay on that sample, the independent 150-case Task A evidence
replay, and the browser-path comparisons under their original run names.
The 85 to 91 Hit@5 change, the 78 to 84 holdout change, and the browser scores
come from separate comparisons. Do not pool their denominators.

## Final public confirmation

`confirmation-results.zip` contains the frozen input manifest, the historical
diagnostic pilots, the scoped and Task B baselines, and both candidate outputs.
Apertus performed all NLI and citation selection. The local E5 encoder ranks
excerpt candidates. The Task A replay reuses the scoped verdicts and cannot
recover missing classification responses. Task B re-runs the same reference
inputs with its revised prompt. Its two inference runs are independent.

The recording of run settings in `run-config.json` includes revisions, workers,
client deadlines and retry settings. Model input and output are reported from
provider usage. `inference_time_ms` measures successful model calls and
excludes failure time and local pipeline work. Task A reports retrieval and
selection time separately.

## Re-score without inference

Install the evaluator dependencies, then extract either archive into a fresh
directory and point the scorer at the run you want to verify.

```sh
uv pip install rapidfuzz scikit-learn
unzip evaluation/benchmark-finish/confirmation-results.zip -d runs/submission-replay
run=runs/submission-replay/confirmation-baseline
PYTHONPATH=src .venv/bin/python -m voting_nli.evaluation.evaluate \
  --cases "$run/cases.jsonl" \
  --expected "$run/expected-labels.jsonl" \
  --predictions "$run/predictions.jsonl"
```

The Task A replay directory has both `predictions.jsonl` and
`baseline-predictions.jsonl`. Evaluate both against the same local cases and
labels. `rag-comparison.json` gives case IDs for changed evidence outcomes and
the manual review records whether the new citations support the predictions.
Use the paired `comparison.json` in the Task B candidate directory for the
baseline and candidate confusion matrices, per-class results and release
checks. The rows of each confusion matrix are gold classes in label order,
and the last column counts missing predictions.
