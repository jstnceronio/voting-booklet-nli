# Stage 1 benchmark evidence

The public v1.1 inputs include a case file and a separate gold file. Use the
case file for inference and the gold file for the official scoring command.
The two archives contain public dataset text, saved predictions, scores, and
the inputs needed to reproduce the scores without an API call.

## Public comparison on 89 claims

| Task | Baseline | Candidate | Missing predictions |
| --- | ---: | ---: | ---: |
| A Macro-F1 | 0.7211 | 0.7211 | 0 / 89 in both |
| A Hit@5 | 48 / 60 | 51 / 60 | Same verdicts |
| B Macro-F1 | 0.6937 | 0.8356 | 0 / 89 in both |

The public confirmation uses 89 unique claims across all nine language pairs.
Each claim has an A and a B case, giving 178 predictions in the baseline.
The archived Task A citation review says 90 in its opening sentence. The
case IDs, labels and predictions establish 89, of which 60 qualify for Hit@5.
The label counts are 30 entailment, 29 neutral and 30 contradiction. We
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

The browser measurements used the same 150 Task A inputs with fresh model
calls and no SDK retries. Only the first two rows share the same time limits.
The limits below are the overall budget and the per-request timeout.

| Mode | Limits (s) | Macro-F1 | Hit@5 | Completed | Median | P90 |
|---|---:|---:|---:|---:|---:|---:|
| Scoped + RAG | 90 / 60 | 0.695 | 74/100 | 124/150 | 38.7 s | 60.2 s |
| Retrieval first | 90 / 60 | 0.652 | 47/100 | 109/150 | 11.7 s | 60.1 s |
| Scoped + RAG | 120 / 90 | 0.651 | 75/100 | 129/150 | 44.5 s | 90.1 s |
| Scoped + RAG | 180 / 120 | 0.714 | 80/100 | 133/150 | 37.0 s | 120.1 s |

At 90 / 60 seconds, reported input tokens averaged 51,435 for scoped + RAG
and 1,802 for retrieval first. These totals omit unreported usage on failed
requests and divide by all 150 inputs. The median and P90 include failures
and model latency but exclude PDF loading and embedding model setup.
HackApertus measures local processing separately by excluding time with a
model request in flight. These browser timings cannot reproduce that score.
For new runs, compare the limits in `benchmark.json` before interpreting
`latency.json` and `scores.json`. See the [browser commands](../../README.md#compare-browser-claim-modes).

## Final public confirmation

`confirmation-results.zip` contains the frozen input manifest, the historical
diagnostic pilots, the scoped and Task B baselines, and both candidate outputs.
Apertus performed all NLI and citation selection. The local E5 encoder ranks
excerpt candidates. The Task A replay reuses the scoped verdicts and cannot
recover missing classification responses. Task B re-runs the same reference
inputs with its revised prompt. Its two inference runs are independent.

Each diagnostic pilot used 18 cases and three workers. Task A exposed
partial support despite matching a gold passage. Task B exposed valid
first-line labels followed by extra prose. Neither pilot contributes to the
89-claim comparison. The main runs used six workers, a 180-second request
timeout, two SDK retries and no browser deadline.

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
for name in confirmation-baseline confirmation-task-a confirmation-task-b; do
  run="runs/submission-replay/$name"
  PYTHONPATH=src .venv/bin/python -m voting_nli.evaluation.evaluate \
    --cases "$run/cases.jsonl" \
    --expected "$run/expected-labels.jsonl" \
    --predictions "$run/predictions.jsonl"
done
```

The Task A replay directory has both `predictions.jsonl` and
`baseline-predictions.jsonl`. Evaluate both against the same local cases and
labels. `rag-comparison.json` gives case IDs for changed evidence outcomes and
the manual review records whether the new citations support the predictions.
Use the paired `comparison.json` in the Task B candidate directory for the
baseline and candidate confusion matrices, per-class results and release
checks. The rows of each confusion matrix are gold classes in label order,
and the last column counts missing predictions.
