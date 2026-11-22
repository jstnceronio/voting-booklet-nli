# Public NLI benchmark

The 22 November 2026 run used `swiss-ai/Apertus-v1.5-70B-thinking` through
CSCS. The HackApertus scorer was run at revision
`5e6957729b77a126006049305ad1ef241211a5b4` against the public OST v1.1 dataset.
[HackApertus starter](https://gitlab.com/ifsoftware/hackapertus-starter) ·
[OST dataset](https://huggingface.co/datasets/OSTswiss/MNLIoverSwissVotingBooklets)

The balanced sample contains 54 cases, 27 per task. It takes the first case
for each of the nine German, French and Italian source-to-claim language pairs
and each of the three gold labels. Each language-pair result covers three cases
per task. The run is a baseline on the selected public cases. Final HackApertus
scoring uses a private held-out set.

## Results

The official scorer accepted all 54 prediction records. Token counts and model
latency are means per case across the calls recorded for each prediction.

| Task | Cases | Macro-F1 | Accuracy | Evidence Hit@5 | Input tokens | Output tokens | Model latency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A · Booklet | 27 | 0.8103 | 22/27 | 7/18 (38.9%) | 59,152 | 535 | 12.82 s |
| B · Reference | 27 | 0.6945 | 20/27 | — | 2,117 | 144 | 2.29 s |

| Task | Same-language macro-F1 (9 cases) | Cross-language macro-F1 (18 cases) |
| --- | ---: | ---: |
| A · Booklet | 0.8857 | 0.7723 |
| B · Reference | 0.5556 | 0.7500 |

The scorer JSON includes macro-F1 for each of the nine language pairs.
The group sizes make these comparisons exploratory.

## Error analysis

- **Task B overpredicted contradiction.** Apertus labelled seven of nine neutral
  cases as contradictions. For `v1.1-row-496-B`, a passage about health insurance
  costs leaves the claim about a road expansion unanswered, so the gold label is neutral.
- **Task A evidence often missed the gold passage.** Of 11 misses, eight had
  citations below the matching threshold, two had a neutral prediction, and
  one had an empty evidence list after both selection attempts. In
  `v1.1-row-334-A`, the label was correct and the highest-scoring quote reached
  88.8 on the scorer’s 0–100 scale, below the cutoff of 90.
- **A matching page can accompany a wrong label.** On `v1.1-row-1322-A`, Apertus
  marked the claimed Federal Council endorsement of the nursing initiative as
  supported. Page 16 contains the Federal Council and Parliament’s objections.
  The case counted as an evidence hit and a label error.

## Reproduction

Prepare the full v1.1 inputs, generate the balanced sample and score the
predictions using the documented commands. The live sample was run in batches
by language pair, then joined by case ID. The six Italian-to-Italian cases were
rerun individually after a batch timeout. The predictor received only the cases
file. The scorer consumed the paired gold file with SHA-256
`6054c14ce3e87cbc5e56200584256e1b5dfac49253b59871295937c2314c41c3`.
[Benchmark commands](../README.md#hackapertus-benchmark)

The local artifacts are `runs/nli-balanced-predictions.jsonl` and
`runs/nli-balanced-score.json`.

The full public release contains 2,976 cases, including 1,488 Task A requests
sharing 60 PDFs. In one local input load before and one after reusing extracted
PDFs, loading time went from 684 s to 24 s and peak process memory went from
892 MiB to 136 MiB. These measurements cover parsing and input validation.
