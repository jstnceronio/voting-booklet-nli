# Can Apertus distinguish an unsupported claim from a contradiction?

This Task A experiment uses the same Apertus model for every variant. A contradiction requires two incompatible facts about the same assertion. For example, two different VAT rates can conflict when both apply to the same measure on the same date. A VAT rate alone tells us nothing about a change to the retirement age.

## Results

**G is opt-in.** On 239 distinct public claims it raised macro-F1 from 0.746 to 0.896 and accuracy from 182/239 to 214/239. Both runs matched 139 of 160 reference passages. G gained two hits on development and lost two on confirmation, where 50/60 fell one hit short of the 85% safeguard. A remains the default.

| Variant | Development macro-F1 | Development Hit@5 | Confirmation macro-F1 | Confirmation Hit@5 | Pooled neutral recall |
|---|---:|---:|---:|---:|---:|
| A | 0.762 | 87/100 | 0.719 | 52/60 | 32/79 |
| B | 0.761 | 92/100 | 0.801 | 52/60 | 34/79 |
| C | 0.794 | 87/100 | 0.864 | 48/60 | 47/79 |
| D | 0.810 | 87/100 | 0.864 | 48/60 | 49/79 |
| E | 0.810 | 87/100 | 0.864 | 48/60 | 49/79 |
| F | 0.881 | 84/100 | 0.921 | 48/60 | 68/79 |
| G | 0.880 | 89/100 | 0.922 | 50/60 | 64/79 |

The clearest comparison is B versus G because both use the same model responses. Preventing the scoped pass from replacing an initial neutral with contradiction rescued 30 neutral claims and missed five real contradictions. Those five cases lost their evidence because neutral predictions carry no citations. Adding retrieved passages to the disagreement check in E produced the same scores as D.

| Claim language | Cases | A correct | G correct |
|---|---:|---:|---:|
| German | 83 | 65 | 76 |
| French | 80 | 58 | 70 |
| Italian | 76 | 59 | 68 |
| Cross-language subset | 155 | 120 | 139 |

In G, gold entailment, neutral and contradiction recall were 75/80, 64/79 and 75/80. Across the two samples, G classified 15 neutral cases as contradictions, down from 46 in A. Separate inference runs can change individual answers. Neither sample is an unseen test set. The development run had 147 completed cases when G was selected. Its advantage over eligible candidates and its minimum recall and evidence counts were already sufficient regardless of the three remaining cases. The table includes all retries.

## Independent repeat

We reran both A and G on the same 89 cases with fresh model calls. G used 334 calls with no cached model answers. Both variants returned all 89 predictions. G improved neutral recall and Hit@5, but its 26/30 entailment recall (86.7%) fell below the 89% threshold. The repeated baseline also got 26/30 entailments right.

| Repeat | Macro-F1 | Correct | Neutral recall | Hit@5 | Mean input / output tokens | Mean model time |
|---|---:|---:|---:|---:|---:|---:|
| A | 0.727 | 66/89 | 11/29 | 51/60 | 63,579 / 835 | 75.3 s |
| G | 0.879 | 78/89 | 22/29 | 54/60 | 64,626 / 1,084 | 62.9 s |

One G response lacked token measurements. Durations depend on provider load and exclude local retrieval and scheduling. The [comparison archive](results.zip) contains both sample summaries with per-class scores, language breakdowns, changed verdict IDs, evidence gains and losses, and usage. To try G, add `--classification-variant G` to a scoped check or batch. Include `--evidence-rag` to match the citation configuration here.

## Variants

| Variant | Full booklet | Proposal pass | When the booklet predicts contradiction and the proposal pass predicts neutral |
|---|---|---|---|
| A | Original | Original | Keep the original verdict |
| B | Explicit conflict rules | Original | Keep the original verdict |
| C | Explicit conflict rules | Explicit conflict rules | Keep the original verdict |
| D | As C | As C | Independently check the original quotes once |
| E | As C | As C | Include up to three additional in-scope E5/BM25 excerpts in the same check |
| F | As D | As D, protect initial neutral | Same review as D |
| G | As B | Original, protect initial neutral | Keep the original verdict |

F was added after the first stage traces showed neutral verdicts changing to contradictions during proposal review. It uses D and keeps a genuine initial neutral when the proposal pass suggests contradiction. It still allows verified entailment and leaves the missing-evidence fallback unchanged. For the first comparison, replay F from D by removing the calls this rule skips. The replay does not consult gold labels or include skipped calls in token or inference time estimates.

G applies the same protection to B, keeping the original proposal prompt without an additional review. This last combination was chosen during development because the revised scoped prompt lost genuine contradictions and citation matches. Replay G from B before opening the confirmation scores. Both protection variants are exploratory. The initial diagnostic also inspected traces from the baseline repeat.

D and E clear the citations and return neutral only if the independent check also returns neutral. A missing proposal, a malformed response or a timeout cannot trigger that change. E falls back to D's evidence if retrieval fails. The final RAG selector runs separately for each non-neutral verdict and cannot change a label.

## Error review

The first 239-case run produced 46 false contradictions on 79 gold-neutral cases. Grouping those 46 by what the claim asks the reader to verify gives 14 Federal Council statements, 4 committee statements, 11 consequences of accepting a proposal, 10 summary statements and 7 other claims about the ballot text. Of these, 31 include a number or date. The counts describe the wording of the claims. They do not establish why a model chose a particular label.

- Row 591 asks about NATO membership in an animal farming vote. A different subject does not rule out the claim.
- Row 763 names a Japanese agreement. The vote concerns Indonesia. The partner and event must match before comparing dates.
- Row 854 asks about retirement age in a vote on a 13th pension payment. The first quote came from another proposal in the same PDF.
- Row 820 attributes a maternity leave recommendation to the government. A tax deduction or a different type of leave is insufficient evidence for that attribution.

In two earlier inference passes, 33 of the 79 neutral claims were labeled contradiction both times. Another 13 changed from neutral to contradiction and 15 went the other way. Matching the final verdict alone cannot distinguish a full-booklet error from a scoped override. The new runs therefore save stage traces.

## Reproduce the comparison

Run from the repository root using the configured Apertus environment and the evaluation and retrieval dependencies described in the main README. The commands below use local copies of the public v1.1 samples. The original 150-case holdout is now development data. The 89-case confirmation sample has also been evaluated before.

```sh
export PYTHONPATH=src
base=runs/20261216-scoped-rag
out=runs/neutral-classification
run_sample() {
  .venv/bin/python evaluation/neutral-classification/run.py \
    --cases "$1/cases.jsonl" --expected "$1/expected-labels.jsonl" \
    --booklets-dir "$2" --output-dir "$3" --workers 6 --variants "${@:4}"
}
run_sample "$base/holdout/scoped" runs/rag-booklets/booklets "$out/development" B C D E
.venv/bin/python evaluation/neutral-classification/project_neutral.py "$out/development" --variant F --booklets-dir runs/rag-booklets/booklets
.venv/bin/python evaluation/neutral-classification/project_neutral.py "$out/development" --variant G --booklets-dir runs/rag-booklets/booklets
.venv/bin/python evaluation/neutral-classification/compare.py "$base/holdout/rag" \
  B="$out/development/B" C="$out/development/C" D="$out/development/D" E="$out/development/E" F="$out/development/F" G="$out/development/G" \
  > "$out/development.json"
pdfs=runs/benchmark-finish/booklets
run_sample "$base/scoped" "$pdfs" "$out/baseline-repeat" A
run_sample "$base/scoped" "$pdfs" "$out/confirmation" B C D E
for v in F G; do
  .venv/bin/python evaluation/neutral-classification/project_neutral.py "$out/confirmation" --variant "$v" --booklets-dir "$pdfs"
done
run_sample "$base/scoped" "$pdfs" "$out/winner-repeat" G
.venv/bin/python evaluation/neutral-classification/compare.py "$base/rag" \
  B="$out/confirmation/B" C="$out/confirmation/C" D="$out/confirmation/D" E="$out/confirmation/E" \
  F="$out/confirmation/F" G="$out/confirmation/G" A-repeat="$out/baseline-repeat/A" G-repeat="$out/winner-repeat/G" \
  > "$out/confirmation.json"
```

Each inference directory is one repetition. Reusing it resumes saved work. Projection requires a new F or G directory and reads the corresponding D or B checkpoints. Use a fresh directory after changing pipeline code or for an independent rerun. Identical calls share responses only within the same case and repetition. The runner saves original and augmented predictions, official-style scores, call counts and trace data. The trace field `elapsed_ms` includes cache hits, so use the summed model durations in `metrics.inference_time_ms` for per-variant comparisons. Token and time means exclude missing measurements and show their denominators.

Compare post-RAG Hit@5 on gold non-neutral cases. Compare verdicts on every case. The confusion matrices use gold rows and predicted columns in entailment, neutral, contradiction order. Language groups refer to the claim language. Cross-language cases are also counted within those groups.

We selected by development macro-F1, preferring the simpler variant within 0.005 of the best eligible result. We compared the first confirmation and an independent repeat against the original and repeated A results. A change to the default requires complete predictions, better macro-F1 on both samples, entailment recall at least 89%, contradiction recall at least 92% and post-RAG Hit@5 at least 85%. The targets for macro-F1, accuracy and neutral recall are 0.80, 82% and 65%. Keep the original default if the evidence is inconclusive.
