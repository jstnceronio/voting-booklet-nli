#let title = "GenAI Challenge: Project Report"
#let team = "Team 01: Ricardo Frei, Justin Ceronio"
#set document(title: title)
#set page(
  paper: "a4",
  margin: (left: 25mm, right: 21mm, top: 39mm, bottom: 25mm),
  header-ascent: 9mm, footer-descent: 8mm,
  header: grid(columns: (1fr, auto), align: (left + horizon, right + horizon),
    text(size: 10pt, weight: "bold")[GenAI Challenge 2026 project report],
    image("ost-report-logo.png", width: 35mm, alt: "OST – Ostschweizer Fachhochschule")),
  footer: text(size: 8pt, grid(columns: (1fr, auto), align: (left, right),
    [#title \ #team], context [Page #counter(page).display("1") \ OST])),
)
#set text(lang: "en", size: 11pt)
#set par(justify: false, leading: 0.78em, spacing: 1.15em)
#set heading(numbering: "1.")
#set table(stroke: 0.4pt + rgb("#dedde0"), fill: (_, y) => if y == 0 { rgb("#ece9ef") })
#show figure.caption: set text(style: "italic", size: 9pt)

#text(size: 24pt, weight: "bold", title)
#v(1pt)
#text(size: 16pt, team)

= Introduction

Swiss federal voting booklets explain what voters are deciding, give the main
arguments on both sides, and present the official recommendations~\[1\]. Finding the
passage that addresses a specific claim can take time, especially when the claim
and the booklet are in different languages. We built a tool that checks claims
against these sources and helps readers find the relevant text.

The project has two stages. The first uses natural language inference (NLI) to
decide whether a reference passage or a full booklet supports a claim,
contradicts it, or leaves it unresolved. The second uses the same classifier to
check a two-speaker explanation of a proposal. The dialogue is aimed at people
without prior knowledge of the topic. It covers what would change, why the
proposal was made, the main arguments on both sides, the official
recommendations, and important caveats.

= System architecture

The Python backend handles PDF extraction, model calls, and audio generation.
It can be used from the command line or through a React interface backed by a
local HTTP server. Both stages use the same NLI classifier, and both use the
selected source document for booklet checks.

#figure(
  image(
    "architecture/task-a.svg",
    width: 100%,
    alt: "Task A parses the PDF, checks the full booklet, and checks the named proposal when its pages can be found. A competing non-neutral verdict must be confirmed using only its cited excerpts. Python keeps the text after the last <|inner_suffix|> tag. The CLI retries transient failures up to twice and allows one correction for invalid evidence or proposal JSON.",
  ),
  caption: [The default Task A workflow checks the full booklet before the proposal.],
) <architecture-task-a>

#figure(
  image(
    "architecture/task-b.svg",
    width: 100%,
    alt: "Task B gives Apertus a claim and a reference passage. Python validates the verdict code and can recover an unambiguous leading digit followed by an explanation. Python reads the text after the last <|inner_suffix|> tag. The CLI retries transient failures up to twice. Invalid verdicts raise an error without a format retry.",
  ),
  caption: [Task B accepts one of three verdict codes and raises an error for malformed responses.],
) <architecture-task-b>

#figure(
  image(
    "architecture/podcast.svg",
    width: 100%,
    alt: "The CLI and browser podcast workflow drafts a two-speaker dialogue for the selected proposal, extracts factual claims, and checks them with Apertus. Flagged claims send the draft back for revision and rechecking. Once all extracted claims pass, Qwen synthesizes the speech.",
  ),
  caption: [Both interfaces verify the script before recording. Unresolved claims block synthesis.],
) <architecture>

= Implementation

#set par(leading: 0.65em, spacing: 0.88em)
== Claim classification and evidence

We benchmarked `swiss-ai/Apertus-v1.5-70B-thinking`~\[2\]. Task A uses PyMuPDF to
extract the full booklet and page boundaries. Task B uses the supplied passage.
Both prompts allow different source and claim languages and restrict the model
to the supplied text. Python reads the reply after the last `<|inner_suffix|>`
tag, or the entire reply if absent. CLI claim checks retry transient failures up to twice. Browser claim checks disable these retries.
Task B accepts 0, 1 or 2 alone or followed by a blank line and an explanation
with letters and no other number-only line.

For a booklet claim labelled entailment or contradiction, a separate model call
selects passage IDs. The backend checks those IDs and looks up the quotation and
PDF page in the extracted text. This keeps the quotation in the original source
language. The result can include up to five quotes, including shorter verbatim
excerpts from the selected pages. Batch predictions are written as JSONL and
include the case ID, label, evidence, token counts and model request time.

By default, Task A also checks the named proposal when PDF bookmarks or printed
headings identify its pages. The checker ranks the candidate excerpts and uses
a competing non-neutral verdict only if a second check on the cited excerpts
confirms it.

The optional evidence RAG step retrieves passages from the full booklet. It
combines BM25 and multilingual E5~\[3\] rankings using reciprocal rank fusion. Once
the classifier has settled the verdict, Apertus sees up to twenty passages
and can select one ID. Python looks up the verbatim quote and page. It
preserves the first four citations and keeps the original evidence when
selection fails or abstains. The browser also offers retrieval first, which
classifies using the retrieved passages in place of the full booklet.

== Dialogue verification and audio

The CLI and browser draft a conversation between a host and an explainer in
sections. Apertus extracts factual statements from the turns. The Stage 1
classifier uses the dialogue to resolve references and the booklet to judge
each assertion. We log the claims, verdicts and page citations.

For a flagged turn, the system can substitute a source sentence or ask
Apertus to revise the wording. It extracts and checks claims again after
each change. If any claim still lacks an entailment verdict with evidence
after two revisions, the workflow stops for review.

Once all sections pass, Qwen TTS~\[4\] voices each turn via LLMHub. We cache
clips for interrupted runs, join them with pauses and check that the WAV
lasts 8–12 minutes before publishing it.

#set par(leading: 0.72em, spacing: 1em)
== Browser interface

Readers can reopen saved checks and select a quote to highlight it in the PDF.
For podcasts, an optional coverage check matches up to ten source topics to
verified claims and flags gaps. German, French and Italian use official booklets.
English uses unofficial summaries, which limit what the system can verify.

= Evaluation

#set par(leading: 0.62em, spacing: 0.79em)
*Published Docker image.* We published the frozen submission (`linux/amd64`) at
#block(inset: 4pt, fill: rgb("#f1eff4"), width: 100%)[#text(size: 10pt)[`registry.gitlab.ost.ch:45023/justin.ceronio/voting-nli:e4df7ce`]]
The CLI reads cases and booklets from read-only mounts under `/data` and
writes predictions to `/output`. The evaluator supplies `BASE_URL` and
`API_KEY` at runtime. Task A defaults to scoped inference with classifier A.
Optional evidence RAG requires separate installation of the retrieval
dependencies and multilingual E5 weights.

== Full public benchmark

On 24 December 2026, we ran the default CLI configurations on all 1,488
public v1.1 rows~\[5\], covering all nine language pairs. Each row yielded a
full-booklet case (A) and a reference-passage case (B). The local evaluator
weights the three labels equally in Macro-F1 and counts missing answers as errors.

#table(
  columns: (1fr, auto, auto, auto, auto),
  inset: 4pt, align: (left, right, right, right, right),
  table.header([*Task*], [*Macro-F1*], [*Accuracy*], [*Hit\@5*], [*Missing*]),
  [A · Full booklet], [0.7201], [73.99%], [863/990 (87.17%)], [6/1,488],
  [B · Reference passage], [0.8520], [85.55%], [—], [1/1,488],
)

Both exceeded the local Macro-F1 thresholds (0.60 for A and 0.70 for B).
Task A identified 167 of 498 neutral claims (33.5%). The run saved 2,969 of
2,976 predictions. To reproduce it, run `prepare_cases` without a row limit
and with `--download-booklets`, then run `run_benchmark` with its default
inference settings. The local score file is `runs/nli-full/scores.json`.

== Sample experiment setup

We paired each of 89 public v1.1 claims~\[5\] with a booklet and a passage (178 cases)
across all nine German, French and Italian language pairs. After excluding 607
previously evaluated rows and screening for reused claims and passages, we
had 29 neutral claims spanning 17 passages. We added 30 claims per other label.
Apertus saw no gold labels. We scored saved predictions offline.
The reproduction steps in `evaluation/benchmark-finish/README.md` use
the cases, labels and predictions in `confirmation-results.zip`.


#figure(
  {
    set text(size: 10pt)
    let node(content) = block(width: 100%, inset: (x: 3pt, y: 5pt),
      fill: rgb("#f1eff4"), radius: 2pt, align(center, content))
    grid(
      columns: (1.1fr, 15pt, 1.08fr, 15pt, 1fr, 15pt, 1fr, 15pt, 1fr),
      rows: (auto, auto), row-gutter: 4pt, align: center + horizon,
      grid.cell(rowspan: 2, node([*Public sample* \ 89 claims])),
      [↗], node([Cases A and B]), [→], node([NLI pipeline]), [→], node([Predictions]),
      [↘], grid.cell(rowspan: 2, node([*Evaluation*])),
      [↘], grid.cell(colspan: 5, node([Gold labels and evidence passages])), [↗],
    )
  },
  caption: [Our local evaluator applies HackApertus scoring rules~\[6\] and matches predictions to gold answers by ID.],
)

#pagebreak(weak: true)
== Sample benchmark results <sample-results>

*Macro-F1* weights all three labels equally. All runs returned 89 answers.
*Hit\@5* measures whether the first five quotes include a match to the gold
passage for the 60 entailments and contradictions.

#table(
  columns: (1fr, auto, auto, auto, auto, auto),
  inset: 4pt, align: (left, right, right, right, right, right),
  table.header([*Configuration*], [*Macro-F1*], [*Hit\@5*], [*Input*], [*Output*], [*Time*]),
  [A · Scoped (CLI default)], [0.721], [48/60], [59,785], [986], [45.9 s],
  [A · Scoped + evidence RAG], [0.721], [*51/60*], [62,304], [1,001], [47.3 s],
  [B · Original prompt], [0.694], [—], [2,061], [182], [7.3 s],
  [B · Revised (default)], [*0.836*], [—], [2,171], [71], [4.2 s],
)

Input and output are mean tokens per case. Time is the mean total duration
of successful model calls per case. It excludes local work and failed attempts.

== Effect of optimisations

*Task A.* Reusing verdicts and revisiting the fifth quote raised Hit\@5 from
80% to 85% without losing a match. We checked all three gains in the PDFs.
One German passage gave both VAT rate changes in a French claim.
Retrieval could only improve citations. The classifier still identified just
10 of 29 neutral claims. It classified the other 19 as contradictions.

*Task B.* The revised prompt requires a conflict about the same subject and
time. Across independent runs, the revised prompt and parser fixed 14 errors
and introduced four. Neutral recall rose from 8/29 to 17/29.

#set par(leading: 0.62em, spacing: 0.82em)
*Cost of the proposal check.* On 36 separate Task A cases, adding the
proposal check to the full-booklet baseline raised Macro-F1 from 0.696 to
0.701 and Hit\@5 from 17/24 to 19/24. Mean input tokens per case rose
from 59,144 to 68,205 (+15.3%).

*Latency.* Local retrieval averaged 45 ms and model selection 1.55 s over
78 searches. On 150 browser cases with equal time limits, retrieval first
cut median latency from 38.7 to 11.7 s versus scoped inference with RAG.
Missing answers rose from 26 to 41 and hits fell from 74/100 to 47/100.
Mean reported input fell from 51,435 to 1,802 tokens per case across all
150 inputs. Failed calls can omit usage. Timing includes failures and excludes
PDF loading and model setup.

#pagebreak(weak: true)
== Proposal-first inference

The optional Task A CLI mode `--booklet-mode proposal-first` reverses the order
in @architecture-task-a. Apertus first reads the proposal pages. It accepts entailment
or contradiction only if a second check using the citations alone agrees.
If the pages are missing, the proposal check fails, the result is neutral or
the citations fail to confirm it, Apertus reads the full booklet once.

#figure(
  grid(columns: (1fr, auto, 1fr, auto, 1.5fr), gutter: 6pt, align: center + horizon,
    block(fill: rgb("#f1eff4"), inset: 7pt)[*89 claims* \ Locate proposal],
    [→], block(fill: rgb("#f1eff4"), inset: 7pt)[Check claim \ and citations],
    [→], stack(spacing: 4pt,
      block(fill: rgb("#e0f3ef"), inset: 5pt, width: 100%)[*66* confirmed directly],
      block(fill: rgb("#f6ebf1"), inset: 5pt, width: 100%)[*23* needed full booklet])),
  caption: [Proposal-first avoided reading the full booklet for 74.2% of claims.],
)

We ran both modes again on the same 89 public claims with classifier A.
Six workers shared the queue. We shuffled the claims and alternated which
mode went first. Both modes returned all 89 predictions. These fresh calls
give a different scoped baseline from @sample-results.

#table(
  columns: (1fr, auto, auto, auto), inset: 4pt, align: (left, right, right, right),
  table.header([*Task A with evidence RAG*], [*Scoped*], [*Proposal-first*], [*Change*]),
  [Macro-F1], [0.6541], [0.7594], [+0.1053],
  [Correct labels], [62/89], [69/89], [+7],
  [Correct neutral labels], [6/29], [12/29], [+6],
  [Hit\@5], [52/60], [50/60], [−2 hits],
  [Mean input tokens], [64,959], [21,450], [−67.0%],
  [Mean output tokens], [823], [747], [−9.3%],
  [Mean total tokens], [65,782], [22,197], [−66.3%],
  [Median elapsed time], [26.12 s], [21.90 s], [−16.2%],
  [90th percentile], [89.47 s], [67.50 s], [−24.6%],
)

Proposal-first corrected eight labels and introduced one error. Six of the
seven additional correct answers were neutral. With retrieval enabled, switching
modes gained three gold matches and lost five.

One proposal-first case lacked token counts. Token means use 88 matched
pairs. All 89 count towards quality and elapsed time, including that 560 s
case. Times include retrieval, waiting and retries but exclude PDF loading,
model setup and queueing.

For the 66 confirmed cases, median time fell from 26.4 to 17.7 s. For the
23 fallbacks it rose from 21.2 to 29.5 s. Fourteen verdicts lacked confirmation,
five were neutral, three checks failed and one proposal could not be located.
Without retrieval, hits fell from 51 to 44 of 60. We kept scoped inference as
the default because it found more gold passages in both comparisons.

Use `run_benchmark` with the Task A confirmation
cases and `--evidence-rag`. Give each `--booklet-mode` a separate output directory.
The proposal-first run records fallback reasons in `proposal-traces.json`.

#pagebreak(weak: true)
#set par(leading: 0.60em, spacing: 0.75em)
== Multilingual performance and errors

#table(
  columns: (1fr, auto, auto),
  inset: 4pt, align: (left, right, right),
  table.header([*89 claims · Before → after*], [*Same language*], [*Cross-language*]),
  [Task A · Evidence hits with RAG], [18/19 → 18/19], [30/41 → *33/41*],
  [Task B · Correct labels with revised prompt], [21/34 → *25/34*], [44/55 → *50/55*],
)

*Separate Task B comparison.* We tested 216 new claims, eight per label
per language pair. Of these, 177 reused earlier passages. Both prompts
answered every case. The table shows correct answers out of 24 per pair.

#table(
  columns: (auto, 1fr, 1fr, 1fr), inset: 3pt,
  table.header([*Source*], [*German claim*], [*French claim*], [*Italian claim*]),
  [German], [17 → 19], [16 → 19], [17 → 18],
  [French], [18 → 21], [19 → 20], [20 → 20],
  [Italian], [20 → 22], [19 → 20], [19 → 20],
)

Macro-F1 rose from 0.742 to 0.824 and accuracy from 76.4% to 82.9%.
Cross-language answers improved from 110/144 to 120/144 and same-language
answers from 55/72 to 59/72. The revised prompt recognised more neutrals
(26 → 44) but fewer contradictions (67 → 63). Both got all 72 entailments right.

*Two examples from the 89 claims.* The revised prompt correctly treated
a drinking-water passage as neutral on women's retirement age (911). It
also introduced an error, accepting a childcare deduction for children
under 16 when the passage specified under 14 (1117).

*Default predictions on the 89 claims.* Task A judged case 911 a contradiction.
Both tasks classified every missed neutral as a contradiction. Each cell gives
the counts for Task A / Task B, with predicted labels across the columns.

#table(
  columns: (1fr, auto, auto, auto), inset: 3pt, align: (left,right,right,right),
  table.header([*Gold label*], [*Entailment*], [*Neutral*], [*Contradiction*]),
  [Entailment], [27 / 30], [0 / 0], [3 / 0],
  [Neutral], [0 / 0], [10 / 17], [*19 / 12*],
  [Contradiction], [0 / 2], [1 / 0], [29 / 28],
)

== Experimental neutral classification

In case 854, the model cited another proposal when checking retirement age. Variant G asks
for an explicit conflict in the full booklet and keeps an initial neutral
when the proposal check suggests contradiction. We compared it with the
default classifier on 150 development claims and the same 89 public claims.
Both used evidence RAG. In this separate experiment the
default scored 52/60 on the 89 claims here, compared with 51/60 above.

#table(
  columns: (1fr, auto, auto),
  inset: 4pt, align: (left, right, right),
  table.header([*Task A · 239 public claims*], [*Default A*], [*Experimental G*]),
  [Macro-F1], [0.746], [*0.896*],
  [Accuracy], [182/239 (76.2%)], [*214/239 (89.5%)*],
  [Correct neutral verdicts], [32/79], [*64/79*],
  [Evidence hits], [139/160], [139/160],
)

*Why G remains optional.* To isolate the rule, we kept G's prompt fixed and
replayed the same responses. Protecting neutral verdicts recovered 30 neutral
claims but missed five genuine contradictions, leaving them without citations.
On the 89 claims, G found 50/60 passages, one below our 85% target.
In a repeat G found 54/60. Both classifiers recognised only 26/30
entailments (86.7%), below our 89% target.

#pagebreak(weak: true)
#set par(leading: 0.78em, spacing: 1.15em)
#set par(leading: 0.69em, spacing: 0.95em)
== Dialogue and audio

The *supervised Sustainability Initiative episode* ran for 8 minutes and
26 seconds across 64 turns in ten sections. Before speech synthesis, Apertus labelled all 39 checked claims
as entailment and supplied quotations. The transcript, audio and verification
log are in `data/examples/verified-podcast/`.

A coding assistant revised the earlier draft using the official booklet and
edited sections where automatic revision failed. For example, it corrected
the population threshold from 9 to 9.5 million. Claim `c015` cites pages
11–12. The assistant also spotted a sentence about recruitment that automatic
extraction missed. We checked it separately with the same NLI pipeline and
included it as `c011`. The logs cover accepted drafts. Even 39 positive verdicts cannot establish that
extraction found every fact.

Earlier browser versions checked claims after recording. In two German runs,
the audio retained all flagged statements.
The Sustainability Initiative episode (8 min 13 s) had 40 of 42 claims marked
as supported. In the Civil Service Act episode (8 min 22 s), 46 of 48 claims
were supported, one was neutral and one was contradicted.

*The draft attached a number to the wrong example.*
In the opening section of a strict run, the draft gave 43 civil-service
days after the second refresher course. Page 26 of the June 2026 German
booklet gives 122 for that example. The 43 refers to military service after
the fourth course. The verifier returned neutral even though the table gives
a conflicting value. That verdict still triggered a revision. The revised
turn described the proposed minimum of 150 days and the recheck cited page 26.
The earlier run recorded both versions under turn `t004`, rounds 0 and 1.
A separate tracked example in `evaluation/heldout-v1.1/round-1.json`
shows a verified revision of turn `t002` with booklet references on
pages 26–27.

*The recording overstated who would lose access to civil service.*
In turn `t036` of the separate 8:22 episode, the explainer said medical
students could no longer do civil service. Page 27 restricts placements
that require a medical, dental or veterinary degree and explicitly permits
service in another field. The advisory reviewer correctly flagged the
statement as contradiction (claim `c020`, pages 25–27). Because this run
reviewed the script after recording, the overstatement is still audible.

*Verification time.* For four claims in a separate German trial, verification
took 122 s with one worker and 165 s with four. Both runs accepted all four
claims. The parallel run generated more tokens (14,280 versus 8,109), so one
trial cannot isolate the effect of concurrency.

*Topic coverage.* In the earlier 8 min 13 s episode, the checker matched
eight of nine booklet topics to supported claims
(`data/examples/podcast/coverage.json`). It flagged the 9.5 million threshold
on page 11. The transcript gives both nine million in `t016` and
9.5 million in `t020`. Checking the flag revealed the inconsistency. A match could
also be too broad. Turn `t028` discusses recruitment without explaining
the conditions for terminating the free movement agreement on page 12.
The match count alone cannot establish completeness or political balance.

#pagebreak(weak: true)
#set par(leading: 0.66em, spacing: 0.88em)
= Limitations

*Benchmark coverage.* The GitLab tag `the-point-of-no-return` points to
`e4df7ce`. The full run used the local CLI with scoped booklet inference
and covers the public v1.1 benchmark. The optimisation comparisons use
smaller samples. The 89-claim sample has only 8–14 cases per language pair.
In the 216-case comparison, one error moves pair accuracy by 4.2 percentage
points. Booklets recur across samples and we reused claims to study neutral
errors. Performance on unseen booklets remains an open question.

*Claim labels and evidence.* The classifier can mistake missing information
for a contradiction or attribute an argument to the wrong side. A verbatim
quote may support only part of a claim. Extracting text from a table can
also separate a number from its column heading.

*Proposal-first.* A convincing excerpt can omit a qualification elsewhere
in the booklet. We reused development claims and ran one paired comparison.
Model variability and service load may explain some of the differences.
The paired results come from local logs outside the tagged repository.

*Dialogue verification.* Extraction can miss facts or change their meaning.
The same model family drafts and checks the dialogue, so errors can recur.
A listener still needs to assess balance and clarity.

*Runtime and reliability.* Both inference and speech synthesis rely on remote
services. Checkpoints and cached audio help recovery, but a timeout can
still leave a prediction or review incomplete.

= Lessons learned

We learned to measure the claim label and the evidence separately. A correct
label can still come with a quotation that is too broad to help the reader.
By reusing the original verdicts, we could measure the benefit of changing
a citation without rerunning classification. The neutral experiment also
showed why we need separate checks for each class. A gain in overall
Macro-F1 can hide missed contradictions.

We also learned how much the wording of a claim matters. In the civil service
example, one number came from a different column and a different point in
time. Checking the spoken wording against the original page made it possible
to see exactly what needed to change. Saving the draft, the verdicts and the
revised text made that correction easy to trace.

= Conclusion

Across all 1,488 public claims, Apertus achieved a Macro-F1 of 0.8520 with a
supplied passage and 0.7201 with a full booklet. Full-booklet Hit\@5 was
87.17%, while neutral recall was 33.5%. In the separate 89-claim experiment,
searching for an additional quotation raised booklet Hit\@5 from 80% to 85%
while leaving every verdict unchanged.

Proposal-first cut mean token use by 66.3% with retrieval but lost two
gold passages in a separate comparison.

The supervised podcast exposed a second gap. All 39 checked claims had
supporting quotes, yet the extractor initially missed one of them. Reviewing
the transcript alongside the source remains important even when every
recorded verdict is positive.

#pagebreak(weak: true)
#set par(leading: 0.62em, spacing: 0.8em)
= Team contributions

*Together*
- We used pair programming on parts of the project. Two features we both
  contributed to were the JSONL batch CLI and multilingual claim classification.
  The CLI connected the challenge input format to booklet inference. The
  classifier work included prompts for distinguishing unsupported claims from
  contradictions across languages.

*Ricardo Frei*
- Set up Docker and GitLab CI and built the first adapter for the challenge’s
  JSONL format.
- Built benchmark preparation and scoring tools. Documented a 54-case baseline
  across all nine language pairs and traced label and citation errors to
  individual cases.
- Cached repeated PDFs in the benchmark loader and tested recovery from
  malformed model labels. In one local comparison, input preparation fell
  from 684 to 24 seconds and peak memory from 892 to 136 MiB.
- Implemented proposal-first inference, citation confirmation and fallback
  to the full booklet. Added tests and logged fallback reasons for the 89-claim comparison.

#block(breakable: false)[
*Justin Ceronio*
- Integrated Apertus with reference and booklet inference. Built page-linked
  evidence and the browser viewer for inspecting citations.
- Built the podcast workflow for drafting dialogue, extracting and checking
  claims, revising unsupported turns and rendering audio.
- Evaluated shorter quotations on held-out cases, compared serial and parallel
  verification, and drafted the project report.
]

#set par(leading: 0.62em, spacing: 0.8em)
= AI usage declaration

- *Codex and Herdr.* Justin Ceronio used Herdr to manage Codex sessions
  for implementation, debugging, writing and slide preparation. Codex also
  helped review and revise this report, compare the implementation with the
  GitLab tag and recalculate the benchmark results. We ran Python and frontend
  tests, rescored saved predictions and checked selected citations against
  the booklets. A coding assistant revised the supervised script and identified
  the missed claim. Apertus checked the changes before synthesis.
- *Apertus v1.5* was used in the application to classify claims, select
  evidence, and draft and revise dialogue. We evaluated its predictions with
  the local evaluator and checked selected claims and quotations against
  the original booklet. The backend resolves quotations from the extracted
  source text using the passage IDs returned by the model.
- *Qwen TTS via LLMHub* generated the speaker audio from the transcript.
  The backend checks the audio format and measures the recording duration
  from the audio samples.

= References

#set text(size: 10pt)
#show link: set text(fill: rgb("#185574"))
#let source(url, title) = link(url, underline(title))
+ Swiss Federal Chancellery. #source("https://www.bk.admin.ch/de/sammlung-der-abstimmungsbuechlein-seit-1978", [Sammlung der Abstimmungsbüchlein seit 1978]). See the
  14 June 2026 booklet, pp. 11–12 and 25–27, for the dialogue examples.
+ Swiss AI Initiative. #source("https://huggingface.co/swiss-ai/Apertus-v1.5-70B", [Apertus v1.5 70B]). Model card and thinking mode configuration.
+ intfloat. #source("https://huggingface.co/intfloat/multilingual-e5-small", [Multilingual E5 Small]). Model card for the retrieval encoder.
+ Qwen Team. #source("https://github.com/QwenLM/Qwen3-TTS", [Qwen3-TTS]). Model family documentation. Our LLMHub endpoint
  exposes the alias `qwen-tts` without specifying a checkpoint.
+ OSTswiss. #source("https://huggingface.co/datasets/OSTswiss/MNLIoverSwissVotingBooklets", [MNLI over Swiss Voting Booklets]). Public benchmark, version 1.1.
+ OST. _GenAI Challenge 2026_, pp. 2–4. HackApertus Track 2A tasks and scoring rules.
