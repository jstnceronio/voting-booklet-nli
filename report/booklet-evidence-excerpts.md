# Booklet evidence excerpt benchmark

Run date: 2026-12-06.

An audit found at least one scoreable page in the extracted booklet for every
baseline miss. For 14 of the 30 misses, a sentence-length segment from an
already selected page also matched the gold passage. This suggested a way to
improve quote granularity without increasing model context or request count.

Booklet NLI now keeps the two highest-ranked model-selected page quotes and
uses up to three slots for verbatim excerpts from the selected pages. It ranks
the excerpts by character-trigram overlap with the claim and uses remaining
page quotes where there are open slots. Each excerpt inherits its source page.
Dialogue verification continues to use the model-selected passages directly.

| Task A, same 90 rows | Hits | Hit@5 | Macro-F1 | Missing predictions |
| --- | ---: | ---: | ---: | ---: |
| Saved baseline | 30/60 | 50.0% | 0.8193 | 4 |
| Saved baseline with excerpt selection | 39/60 | 65.0% | 0.8193 | 4 |

The unchanged official evaluator scored both sets. The replay reuses the saved
labels and model-selected passages, then applies the production excerpt
selector with the original claim as its only query. It recovered nine hits
without losing any baseline hits. The replay checked that every output quote
is an exact substring of a model-selected passage on the same page and that
there are at most five. Model usage and labels are shared by design.

Two other evidence experiments used the same Task A rows. Selecting shorter
passages across the whole booklet scored 29/60 on the saved labels, with nine
additional selection failures. An extra model call to refine only the selected
pages scored 32/60 and added about 1,121 input tokens per expected case.
Separately, a full rerun with a prompt that emphasized section matching scored
28/60 with seven missing predictions. Replaying the excerpt selector on those
same responses raised the score to 32/60. The section-matching prompt was
discarded.

This is a development-set result. Lexical ranking can miss cross-language
paraphrases or surface text that addresses only part of a claim. A fuzzy match
can reward an excerpt that overlaps the gold passage but is insufficient by
itself. Retaining the two leading page quotes gives readers broader context.
Measure the gain on a fresh sample before using 65.0% as an estimate of
held-out performance.
