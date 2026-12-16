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
arguments on both sides, and present the official recommendations. Finding the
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
official booklet as the source when a PDF is supplied.

#figure(
  image(
    "architecture/task-a.svg",
    width: 100%,
    alt: "Task A parses the PDF, checks the full booklet, and checks the named proposal when its pages can be found. A competing non-neutral verdict must be confirmed using only its cited excerpts. Python keeps the text after the last <|inner_suffix|> tag. The CLI retries transient failures up to twice and allows one correction for invalid evidence or proposal JSON.",
  ),
  caption: [Task A checks the full booklet, then rechecks competing verdicts against the cited excerpts.],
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
    alt: "The strict CLI podcast workflow drafts a two-speaker dialogue for the selected proposal, extracts factual claims, and checks them with Apertus. Flagged claims send the draft back for revision and rechecking. Once all extracted claims pass, Qwen synthesizes the speech.",
  ),
  caption: [The strict CLI podcast workflow revises and rechecks flagged claims before speech synthesis.],
) <architecture>

= Implementation

== Claim classification and evidence

We benchmarked `swiss-ai/Apertus-v1.5-70B-thinking`. Task A uses PyMuPDF to
extract the full booklet and page boundaries. Task B uses the supplied passage.
Both prompts allow different source and claim languages and restrict the model
to the supplied text. Python reads the reply after the last `<|inner_suffix|>`
tag, or the entire reply if absent. Only the CLI retries transient failures.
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
combines BM25 and multilingual E5 rankings using reciprocal rank fusion. Once
scoped inference has settled the verdict, Apertus sees up to twenty passages
and can select one ID. Python looks up the verbatim quote and page. It
preserves the first four citations and keeps the original evidence when
selection fails or abstains. The browser also offers retrieval first, which
classifies using the retrieved passages in place of the full booklet.

== Dialogue verification and audio

The strict dialogue workflow starts with a draft for a host and an explainer.
For the full podcast, it builds the dialogue in sections. It extracts factual
assertions as spans of the original turns and uses the Stage 1 classifier to
check them against the booklet. The surrounding dialogue helps resolve who or
what a claim refers to. The verdict itself is based on the booklet. The log
records the extracted claims, labels and page evidence. An assertion labelled
neutral or contradiction triggers a revision and another check. The workflow
allows up to two revision rounds and requires source evidence for every
extracted factual claim before it finalizes the section.

The audio command sends the verified turns to LLMHub's Qwen TTS endpoint. It
uses a different voice for each speaker and joins the clips into a WAV file
with short pauses. Generated speech clips are cached, so a later attempt can
reuse turns that have already been rendered.

== Browser interface

The browser interface lets a reader submit a claim, see its verdict and open
the PDF with the matching evidence highlighted. It also has an on-demand
podcast mode that records the draft first and then checks the recorded text.
The review highlights claims that were contradicted, unsupported or left
unchecked. This mode leaves the recording as it was and keeps the review
separate from the strict workflow shown in @architecture.

= Evaluation
#set par(leading: 0.72em, spacing: 1em)

== Stage 1 NLI on 150 public rows

We used the official HackApertus evaluator and version 1.1 of the Swiss
voting booklet dataset. The sample contains 150 public rows, with 50 per gold
label and 16–17 per claim/source language pair. Each row supplied one booklet
case (Task A) and one reference-passage case (Task B). Both tasks used
`swiss-ai/Apertus-v1.5-70B-thinking`. The evaluator treats a missing
prediction as an error and averages F1 equally across the three labels.
Task A Hit\@5 measures whether any of the first five quotes matches the gold
passage on the 100 gold entailment and contradiction cases.

#table(
  columns: (1fr, auto, auto, auto, auto),
  inset: 5pt,
  align: (left, right, right, right, right),
  table.header([*Task*], [*Macro-F1*], [*Accuracy*], [*Hit\@5*], [*Missing*]),
  [A · Scoped booklet], [0.756], [76%], [85/100], [1/150],
  [B · Reference passage], [0.806], [82%], [—], [0/150],
)

Task B correctly classified all 50 entailment and all 50 contradiction cases.
It correctly classified 23 of 50 neutrals and called the other 27 contradictions.
The resulting class F1 scores were 1.000 for entailment, 0.630 for neutral and
0.787 for contradiction. For example, the French reference for case `v1.1-row-525-B` describes a
reform of individual income taxation. It gives no evidence about the VAT
change alleged in the claim. The baseline called this a contradiction.

#block(sticky: true)[Macro-F1 by language pair, shown as Task A / Task B (cases per task).]
#table(
  columns: (auto, 1fr, 1fr, 1fr),
  inset: 4pt,
  table.header([*Source*], [*German claim*], [*French claim*], [*Italian claim*]),
  [German], [0.609 / 0.694 (17)], [0.790 / 0.694 (16)], [0.590 / 0.812 (17)],
  [French], [0.653 / 0.738 (16)], [0.756 / 0.790 (17)], [0.886 / 0.822 (17)],
  [Italian], [0.886 / 0.886 (17)], [0.939 / 0.878 (17)], [0.556 / 0.861 (16)],
)

French claims with Italian sources scored highest for Task A in this sample.
Italian claims with Italian sources scored lowest for Task A and scored 0.861
for Task B. Both pairs contain few cases. They show where to inspect errors
before drawing broader conclusions about languages.

== Evidence retrieval with a fixed verdict

We replayed evidence RAG on the saved Task A verdicts. The original sample
gained six hits and lost none. A second sample contained 150 fresh Task A
cases. It gained seven hits and lost one. Both replays kept the original
labels and response coverage. On the fresh sample, the replacement lost a
match because it gave the annual share of GDP and omitted the equivalent
CHF 4–8 billion figure. A new citation in another case directly recorded
the Federal Assembly's recommendation to reject the initiative. Several
other gains matched part of the gold passage and supported only part of
the claim.

#table(
  columns: (1fr, auto, auto, auto, auto),
  inset: 4pt,
  align: (left, right, right, right, right),
  table.header([*Task A sample*], [*Hit\@5 before*], [*Hit\@5 after*], [*Macro-F1*], [*Missing*]),
  [Original 150 cases], [85/100], [91/100], [0.756], [1/150],
  [Fresh 150 cases], [78/100], [84/100], [0.730], [0/150],
)

On the fresh sample, cross-language matches rose from 50/65 to 54/65 and
same-language matches rose from 28/35 to 30/35. Recall\@20 was 95/97 for
eligible cases where retrieval ran. The selection step averaged 1.48 seconds
and 2,512 input tokens across its 128 model calls.

Earlier experiments used shorter verbatim excerpts and a proposal-summary
heuristic. On a separate 36-case Task A sample, the summary heuristic
raised hits from 9/24 to 11/24 with Macro-F1 fixed at 0.772. The result
and its saved replays are in `evaluation/summary-evidence/`.

== Fresh confirmation on 89 public rows

The confirmation used 89 fresh claims shared across Tasks A and B.
We screened out 607 prior dataset rows and normalized claim and reference
text to detect reuse from the earlier experiments. All nine language
pairs are present. There are 30 entailments, 29 neutrals and 30
contradictions. Only 29 unique neutral claims remained under the earlier
reference exclusions. These 29 claims use 17 distinct reference passages.
The inputs and selection seed are saved in the confirmation archive.

The controlled runs used the same Apertus model, six workers, a
180-second request timeout and two SDK retries. We used the CLI inference
path without a browser deadline. Task A replay changes only citations on
saved scoped verdicts. Task B sends independent requests to Apertus for
the two prompts. Two 18-case diagnostic pilots preceded confirmation. The
Task A pilot exposed partial support among improved matches. The Task B
pilot exposed responses that put a valid label before extra prose.

=== Task A comparison against the existing fifth quote

The evidence selector now compares each proposed replacement with the
existing fifth quotation. It can keep the original if a new quote omits
a material figure, qualification or attribution. The first four quotes
and verdict stay fixed. Duplicate quotes, invalid IDs and selection
failures leave the original evidence in place.

Hit\@5 rose from *48/60 to 51/60*. Macro-F1 stayed at 0.721 and both
runs returned all 89 predictions. All three gains were cross-language
(30/41 to 33/41). Same-language hits stayed at 18/19. We inspected the
three added quotations against the claims and the booklet pages.

#table(
  columns: (auto, auto, 1fr),
  inset: 4pt,
  table.header([*Case row*], [*PDF page*], [*What the citation establishes*]),
  [302], [47], [The Italian booklet gives the French claim's 20–40% tariff reduction on Indonesian palm oil and the annual limit of 12,500 tonnes.],
  [95], [7], [The French proposal summary gives age 65 for both women and men, as the German claim states.],
  [268], [7], [The German proposal summary gives both VAT changes stated in French, from 2.5% to 2.6% and from 7.7% to 8.1%.],
)

Recall\@20 was 59/59 on eligible cases where retrieval ran. Of 78
selector calls, 12 returned invalid replies and kept the original
quotes. Mean selection time was 1.55 s, with about 2,874 additional
input tokens per call. Mean local retrieval time was 45 ms. The
candidate gained three validated hits, lost none and met the release
gates. It is available through `--evidence-rag` and the browser's
additional citation search. The CLI defaults to scoped inference.

=== Task B reference-only prompt

We asked Apertus to decide whether the reference explicitly supports
or conflicts with the claim for the same subject, proposal and time
period. A passage that merely discusses a different subject supplies
neither support nor a conflict. The format parser accepts a lone label or
recovers it when Apertus supplies the label on its own first line followed
by a blank line and extra prose. This parser and prompt apply only to
reference cases.

On the fresh 89 cases, Macro-F1 rose from *0.694 to 0.836* and both
runs returned all 89 predictions. Neutral recall rose from 8/29 to
17/29. Correct classifications increased from 65 to 75. Fourteen cases
were corrected and four regressed. The candidate met the release gates
for Macro-F1, coverage and recall.

#table(
  columns: (1fr, auto, auto, auto, auto),
  inset: 4pt,
  align: (left, right, right, right, right),
  table.header([*Gold class*], [*Correct before*], [*Correct after*], [*F1 before*], [*F1 after*]),
  [Entailment], [30/30], [30/30], [0.968], [0.968],
  [Neutral], [8/29], [17/29], [0.421], [0.739],
  [Contradiction], [27/30], [28/30], [0.692], [0.800],
)

Cross-language accuracy rose from 44/55 to 50/55. Same-language
accuracy rose from 21/34 to 25/34. French sources paired with Italian
claims declined from 8/8 to 7/8. For `v1.1-row-911-B`, the new prompt
correctly labels a claim about women's retirement age as neutral
against a passage about the drinking-water initiative. A persistent
failure mode is numerical grounding. In `v1.1-row-1117-B`, the candidate
returned entailment for a claim that says under 16, while the source
specifies under 14. The baseline had classified it as a contradiction.

Mean input tokens per prediction rose from 2,061 to 2,171, and mean
output tokens fell from 182 to 71. Median successful model-call time
was 0.411 s before and 0.416 s after. The mean fell from 7.29 s to
4.20~s. These measured model times exclude scheduling and local
work, and the runs were independent.

== Task B across nine language pairs

We tested 216 new claims, eight per label in each pair. Because 177 cases
reused earlier passages, we kept this sample separate from the confirmation.
Both prompts returned all 216 predictions.

#block(breakable: false)[
  Correct predictions out of 24 per pair, from the prior to the revised prompt.
  #table(
    columns: (auto, 1fr, 1fr, 1fr),
    inset: 4pt,
    table.header([*Source*], [*German claim*], [*French claim*], [*Italian claim*]),
    [German], [17 → 19], [16 → 19], [17 → 18],
    [French], [18 → 21], [19 → 20], [20 → 20],
    [Italian], [20 → 22], [19 → 20], [19 → 20],
  )
]

Accuracy rose in eight pairs and held steady in one. Correct predictions
rose from 110/144 to 120/144 across languages and from 55/72 to 59/72
within languages. Overall accuracy rose from 76.4% to 82.9% (165 to 179
correct) and Macro-F1 from *0.742 to 0.824*. The revised prompt identified
more neutrals (26 to 44) but fewer contradictions (67 to 63). Both prompts
classified all 72 entailments correctly.

== Browser latency and timeouts

We made fresh predictions on the same 150 Task A cases for each browser
run. The first comparison uses a 90-second overall limit and 60 seconds
per request in both modes. The last two rows vary those limits for the
scoped mode with evidence RAG. SDK retries were disabled.

#table(
  columns: (1.65fr, auto, auto, auto, auto, auto, auto),
  inset: 4pt,
  align: (left, right, right, right, right, right, right),
  table.header([*Mode*], [*Limits (s)*], [*Macro-F1*], [*Hit\@5*], [*Missing*], [*Median*], [*P90*]),
  [Scoped + RAG], [90 / 60], [0.695], [74/100], [26], [38.7 s], [60.2 s],
  [Retrieval first], [90 / 60], [0.652], [47/100], [41], [11.7 s], [60.1 s],
  [Scoped + RAG], [120 / 90], [0.651], [75/100], [21], [44.5 s], [90.1 s],
  [Scoped + RAG], [180 / 120], [0.714], [80/100], [17], [37.0 s], [120.1 s],
)

Latency includes failed attempts and excludes PDF loading and embedding-model
initialization. Retrieval first used 1,802 reported input tokens per expected
case versus 51,435 for scoped with RAG. The averages omit usage on failed
requests and divide by all 150 cases. The retrieval-first speedup came with
fewer completed predictions and fewer evidence matches. The longer scoped
limit saw 13 timeouts versus 20 at the 120-second limit. Separate Apertus calls
can vary, so the change in median latency cannot be isolated from service
or response variation. We keep scoped inference as the browser default.

== Reproducing the measurements

Use the frozen cases, gold labels and booklet PDFs, and set `MODEL` to the
Apertus model recorded for the run. The benchmark runner saves predictions,
failures and official evaluator results. Set the shell paths to the matching
case file, gold file, and booklet directory before running:

```sh
python -m voting_nli.evaluation.run_benchmark \
  --cases "$CASES" --expected "$GOLD" --booklets-dir "$BOOKLETS" \
  --workers 6 --output-dir runs/scoped

python -m voting_nli.evaluation.run_benchmark \
  --cases "$CASES" --expected "$GOLD" --booklets-dir "$BOOKLETS" \
  --workers 6 --evidence-rag --baseline-predictions runs/scoped/predictions.jsonl \
  --output-dir runs/rag-replay

python -m voting_nli.evaluation.evaluate \
  --cases "$CASES" --expected "$GOLD" --predictions runs/rag-replay/predictions.jsonl
```

The archives in `evaluation/benchmark-finish/` include inputs, gold labels
and predictions for offline scoring. `historical-results.zip` preserves the
original run names, `confirmation-results.zip` includes the pilots and
confirmation, and `language-comparison.zip` covers the 216 Task B cases.

For fresh web runs use `--web-mode scoped --evidence-rag` or
`--web-mode retrieval-first` with a new output directory. Compare
`latency.json` and `scores.json` and check the `browser_limits` in
`benchmark.json` before comparing those numbers. The original 90/60
comparison and the 120/90 timing came from earlier timeout configurations.

== Evaluating the proposal-specific check

We compared the current Task A checker with the full-booklet baseline on 36
additional public v1.1 claims. The sample had four cases per combination of
claim language and gold label. Both versions returned all 36 predictions.
Hit\@5 uses the 24 gold entailment and contradiction cases.

#table(
  columns: (1fr, auto, auto, auto),
  inset: 4pt,
  align: (left, right, right, right),
  table.header([*Task A variant*], [*Macro-F1*], [*Accuracy*], [*Hit\@5*]),
  [Full-booklet baseline], [0.696], [25/36 (69.4%)], [17/24 (70.8%)],
  [Current proposal-specific checker], [0.701], [26/36 (72.2%)], [19/24 (79.2%)],
)

The current checker gained three evidence matches and lost one. Mean input
tokens per case rose from 59,144 to 68,205 (+15.3%). It correctly labelled four
of 12 neutral claims, down from eight with the baseline. The saved results
and reproduction instructions are in `evaluation/evidence-pipeline/`.

== Stage 2 · Dialogue and audio

#block(breakable: false)[
  The archived German two-speaker episode on the Sustainability Initiative ran
  8 minutes and 13 seconds. After recording, the advisory review marked 40 of 42
  extracted claims as supported and two as unsupported. Both flagged claims
  remain in the audio. The recording, transcript and review are in
  `data/examples/podcast/`.
]

We also generated a German two-speaker episode about the proposed amendment to
the Civil Service Act. The saved WAV was 8 minutes and 22 seconds long, within
the required 8–12 minutes. The advisory review checked 48 extracted claims.
It labelled 46 as entailment, one as neutral and one as contradiction.
The recording and its transcript were saved before the review, so both
flagged claims are still in that version.

The repository also includes an 8:13 German Sustainability Initiative
recording in `data/examples/podcast/`, with the corresponding transcript and
advisory review. The review marked 40 of 42 extracted claims as supported.
Those two flags were recorded after speech synthesis. The final demo can
play saved audio, show the review and demonstrate strict revision separately.
A full-length recording from the strict workflow would close the verification
gap in these examples.

== Where Apertus fell short

*An unrelated reference produced a contradiction verdict.*
On an earlier Task B development sample, Apertus correctly identified 12 of 30
neutral claims. It called 16 contradictions. Two requests timed out. One claim
concerned a CHF 22 minimum wage, while its reference discussed synthetic
pesticides. Nothing in that passage conflicts with the wage claim. The
model's verdict would tell a reader that the source refuted something it
never addressed.

*Apertus reversed a recommendation across languages.*
In held-out case `v1.1-row-1311-A`, the French claim said the Federal Council
and Parliament supported the affordable-housing initiative. The Italian
reference explicitly says both institutions rejected it. Apertus returned
entailment and cited pages 15 and 32. The expected label was contradiction.
The page references let a reader catch the error, but the model had already
assigned the opposite verdict. The input, gold reference and prediction can
be compared by case ID in `evaluation/heldout-v1.1/`.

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
The transcript and finding are in `runs/podcast-20261201-04/`.

= Limitations

*Benchmark coverage.* The historical 150-row comparison and the 89-row
confirmation cover all nine language pairs. Each pair has between eight and
17 cases in these comparisons, so a few errors can move the score substantially.
Even with 24 cases per pair in the separate Task B comparison, one error
changes a pair’s accuracy by 4.2 percentage points. Booklets can recur
across samples. The exam benchmark uses unseen cases from the tagged
submission. Performance on unseen booklets remains an open question.

*Claim labels and evidence.* The classifier sometimes reads a lack of
support as a contradiction. It can also confuse who made a statement
when a booklet presents several sides of an argument. A quotation can be
copied accurately from the correct page and still cover only part of the
claim. PDF extraction adds another source of error, especially when a
table or chart relies on the layout to connect labels and numbers.

*Dialogue verification.* The workflow checks the assertions it extracts.
It can miss a factual statement or lose some of its meaning when breaking
a speaker's turn into claims. The same model family drafts and checks the
dialogue, so the two steps can make similar mistakes. Claim checks also
leave questions about overall balance and clarity open. A human review can
compare the whole script with the booklet and assess how it sounds to a
listener.

*Runtime and reliability.* Booklet checks send the full extracted text to
the model, which increases token usage. Both inference and speech synthesis
depend on remote services. Checkpoints and cached audio make it possible to
resume some interrupted work, but a timeout can still leave a prediction or
review incomplete.

= Lessons learned

We learned to measure the claim label and the evidence separately. A correct
label can still come with a quotation that is too broad to help the reader.
Keeping the original predictions and changing only the excerpt selection let
us measure that change without paying for another set of model calls.

We also learned how much the wording of a claim matters. In the civil service
example, one number came from a different column and a different point in
time. Checking the spoken wording against the original page made it possible
to see exactly what needed to change. Saving the draft, the verdicts and the
revised text made that correction easy to trace.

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

#block(breakable: false)[
*Justin Ceronio*
- Integrated Apertus with reference and booklet inference. Built page-linked
  evidence and the browser viewer for inspecting citations.
- Built the podcast workflow for drafting dialogue, extracting and checking
  claims, revising unsupported turns and rendering audio.
- Evaluated shorter quotations on held-out cases, compared serial and parallel
  verification, and drafted the project report.
]

= AI usage declaration

- *Herdr and Codex.* Justin Ceronio used the Herdr orchestrator to manage
  Codex sessions while working on the application, report and presentation.
  He used the following seven skills in those sessions.
  - *Prototype* helped build the first browser interface around the existing CLI.
  - *Ponytail* guided small code changes that reused the existing claim-checking
    and podcast workflows.
  - *Impeccable* helped refine the interface layout, controls and PDF viewer.
  - *Diagnosing Bugs* helped trace podcast failures through saved verification
    logs and reproduce failures in GitLab CI.
  - *Writing for Agents* helped document project decisions and development
    instructions for subsequent sessions.
  - *PDF* helped check the course requirements, voting booklets, English
    summaries and placement of evidence highlights.
  - *Presentations* helped prepare the OST slide deck and its speaker notes.

  Checks included running the Python and frontend tests, comparing cited
  numbers with the original booklet, and checking the slides' reported scores
  against the saved evaluator output. For the final benchmark work, Codex
  agents helped implement and test the Task A and Task B changes and update
  the report and slides. We used frozen evaluation inputs, checked the
  benchmark calculations and reviewed sample predictions against their sources.
- *Apertus v1.5* was used in the application to classify claims, select
  evidence, and draft and revise dialogue. We evaluated its predictions with
  the official evaluator and checked selected claims and quotations against
  the original booklet. The backend resolves quotations from the extracted
  source text using the passage IDs returned by the model.
- *Qwen TTS via LLMHub* generated the speaker audio from the transcript.
  The backend checks the audio format and measures the recording duration
  from the audio samples.
