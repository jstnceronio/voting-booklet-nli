# Joint booklet inference

The joint mode asks Apertus for the label and passage IDs in one JSON object. The separate mode classifies first, then requests passage IDs for a non-neutral label. Both modes validate source IDs and resolve the original quotations and page numbers locally. They run the same excerpt and summary retrieval logic. Reference NLI and dialogue grounding use their own existing inference paths.

## Paired evaluation

We sampled two groups of 18 Task A cases, each with two cases per claim language (German, French, Italian) and gold label. The pilot uses previously evaluated rows. The fresh group excludes earlier evaluated IDs and exact case-folded claim and reference texts. Booklets can recur. Gold labels were available for sampling and scoring only. Both groups use public v1.1 booklets already downloaded locally.

Both modes used swiss-ai/Apertus-v1.5-70B-thinking. The first joint prompt lost accuracy on the pilot. We revised it to put the claim after the source and request the decisive source fact before the verdict. The revised pilot reuses the original separate-mode measurements. On the fresh sample we ran both modes together, alternating pair order after a seeded shuffle with up to six cases in flight. The timer covers inference, API waits, validation, repair and local quote selection. PDF parsing and case loading occur before timing. The official scorer includes missing predictions as wrong. Cost uses all observed API usage, including the calls for failed predictions. Request counts are application calls; a transport retry inside the SDK is included in elapsed time and may lack separate usage. P90 uses the nearest-rank case latency. One live run per case gives a sample of endpoint behavior. The benchmark records an error and continues to the next case. The production batch CLI stops on an invalid prediction after repair and preserves the previous output file.

| Sample | Mode | Input tokens/case | Output tokens/case | Median | P90 | Calls (repairs) | Missing | Macro-F1 | Evidence Hit@5 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Pilot | Separate | 62,904 | 604 | 55.0 s | 129.3 s | 32 (1) | 0 | 0.828 | 9/12 |
| Pilot | Joint | 43,634 | 552 | 22.3 s | 57.5 s | 22 (4) | 3 | 0.841 | 6/12 |
| Fresh | Separate | 64,715 | 426 | 36.6 s | 199.0 s | 34 (0) | 0 | 0.669 | 7/12 |
| Fresh | Joint | 41,504 | 135 | 17.2 s | 44.3 s | 22 (4) | 3 | 0.597 | 7/12 |

Joint mode passed the 25% input-token savings target on both samples (31% pilot, 36% fresh). Its fresh median latency fell by 53%. Three cases per sample still failed validation after repair. Separate mode remains the default because it returned a valid prediction on every case and achieved higher fresh macro-F1.

## Reproduction

Use the project Python environment with the starter evaluator's dependencies, scikit-learn and rapidfuzz. From the repository root, unpack the recorded data in a new run directory. Re-scoring the saved records does not need model credentials.

```sh
unzip evaluation/joint-booklet/records.zip -d runs/joint-replay
curl -fsSL https://gitlab.com/ifsoftware/hackapertus-starter/-/raw/main/evaluate.py -o runs/joint-replay/evaluate.py
.venv/bin/python evaluation/joint-booklet/score.py runs/joint-replay/fresh runs/joint-replay/evaluate.py
```

For fresh inference, download the referenced PDFs and use an empty records directory. The runner resumes existing completed case/mode records, including failures. Run the two modes together to preserve paired ordering.

```sh
sample=runs/joint-replay/fresh-live
mkdir -p "$sample"
cp runs/joint-replay/fresh/{cases.jsonl,expected-labels.jsonl,booklets.json} "$sample/"
cp evaluation/heldout-v1.1/download.py "$sample/download.py"
.venv/bin/python "$sample/download.py"
PYTHONPATH=src .venv/bin/python evaluation/joint-booklet/compare.py "$sample/cases.jsonl" "$sample/records"
.venv/bin/python evaluation/joint-booklet/score.py "$sample" runs/joint-replay/evaluate.py
```
