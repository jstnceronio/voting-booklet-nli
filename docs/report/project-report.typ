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

LLMHub's Qwen TTS endpoint renders each verified turn in the speaker's
voice. The backend caches the clips and joins them with short pauses in a WAV file.

== Browser interface

Readers can check a claim and open the PDF with its evidence highlighted.
The browser's advisory podcast mode records the draft first, then flags
contradicted, unsupported or unchecked claims without changing the audio.

= Evaluation

== Experimental setup

We compared saved predictions for *89 public claims* from the Swiss voting
booklet dataset v1.1 across all
nine combinations of German, French and Italian. After excluding 607 previously
used rows and checking for repeated claims and passages, 29 eligible neutral
claims remained. We added 30 entailments and 30 contradictions for balance.

Apertus v1.5 checked each claim against the booklet (Task A) and the supplied
passage (Task B). The gold labels were held back for scoring.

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
  caption: [The official HackApertus evaluator pairs each prediction with its gold answer by case ID.],
)

== Main benchmark results

*Macro-F1* gives the three labels equal weight. Missing predictions count as
errors. *Hit\@5* counts how often one of the first five quotations matches the
gold passage. Only the 60 claims labelled entailment or contradiction qualify.

#table(
  columns: (1fr, auto, auto, auto),
  inset: 4pt, align: (left, right, right, right),
  table.header([*Public comparison*], [*Cases*], [*Macro-F1*], [*Hit\@5*]),
  [A · Scoped booklet (CLI default)], [89], [0.721], [48/60 (80.0%)],
  [A · Scoped booklet + optional evidence RAG], [89], [0.721], [*51/60 (85.0%)*],
  [B · Revised reference prompt (default)], [89], [*0.836*], [—],
)

== Effect of optimisations

*Task A.* Revisiting only the fifth quote added three matches and lost none.
We checked all three in the PDFs because a match can support only part of a
claim. One German passage gave both VAT rate changes in a French claim.

*Task B.* The revised prompt requires a conflicting fact about the same subject
and time. Across independent runs, the new prompt and parser corrected 14
answers and introduced four errors.

#table(
  columns: (1fr, auto, auto),
  inset: 4pt, align: (left, right, right),
  table.header([*Task B · Same 89 claims*], [*Original*], [*Revised*]),
  [Macro-F1], [0.694], [*0.836*],
  [Neutral recall], [8/29 (27.6%)], [*17/29 (58.6%)*],
  [Mean output tokens per case], [182], [71],
)

#pagebreak(weak: true)
#set par(leading: 0.62em, spacing: 0.82em)
*Cost of the proposal check.* On 36 separate Task A cases, adding the
proposal check to the full-booklet baseline raised Macro-F1 from 0.696 to
0.701 and Hit\@5 from 17/24 to 19/24. Mean input tokens per case rose
from 59,144 to 68,205 (+15.3%).

*Latency.* Local retrieval averaged 45 ms and model selection 1.55 s over
78 searches. On 150 browser cases with equal time limits, retrieval first
cut median latency from 38.7 to 11.7 s versus scoped inference with RAG.
Missing answers rose from 26 to 41 and hits fell from 74/100 to 47/100.
Timing includes failures and excludes PDF loading and model setup.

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

== Experimental neutral classification

A proposal check can overturn a correct neutral verdict. Variant G asks
for an explicit conflict in the full booklet and keeps an initial neutral
when the proposal check suggests contradiction. We compared it with the
default classifier on 150 development claims and the same 89 public claims.
Both used evidence RAG.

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
In a repeat it found 54/60 but recognised only 26/30 entailments (86.7%),
below our 89% target.

#pagebreak(weak: true)
#set par(leading: 0.78em, spacing: 1.15em)
== Dialogue and audio

The *supervised Sustainability Initiative episode* ran for 8 minutes and
26 seconds. Before speech synthesis, Apertus labelled all 39 checked claims
as entailment and supplied quotations. The transcript, audio and verification
log are in `data/examples/verified-podcast/`.

A coding assistant revised the earlier draft using the official booklet and
edited sections where automatic revision failed. For example, it corrected
the population threshold from 9 to 9.5 million. Claim `c015` cites pages
11–12. The assistant also spotted a sentence about recruitment that automatic
extraction missed. We checked it separately with the same NLI pipeline and
included it as `c011`. The logs cover accepted drafts. Even 39 positive verdicts cannot establish that
extraction found every fact.

In two earlier German recordings, the advisory reviewer ran after synthesis.
The Sustainability Initiative episode (8 min 13 s) had 40 of 42 claims marked
as supported. In the Civil Service Act episode (8 min 22 s), 46 of 48 claims
were supported, one was neutral and one was contradicted. Each recording
retained both flagged claims.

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

= Limitations

*Benchmark coverage.* These results come from saved public runs. Each of
the nine language pairs had only 8–14 cases in the 89-claim comparison.
In the 216-case comparison, one error shifts pair accuracy by 4.2 percentage
points. Some booklets recur, and we reused those claims to study neutral errors.
The examiners will evaluate the tagged submission on unseen cases.
Performance on unseen booklets remains an open question.

*Claim labels and evidence.* The classifier sometimes reads a lack of
support as a contradiction. It can also confuse who made a statement
when a booklet presents several sides of an argument. A quotation can be
copied accurately from the correct page and still cover only part of the
claim. PDF extraction adds another source of error, especially when a
table or chart relies on the layout to connect labels and numbers.

#pagebreak(weak: true)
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
By reusing the original verdicts, we could measure the benefit of changing
a citation without rerunning classification. The neutral experiment also
showed why we need separate checks for each class. A gain in overall
Macro-F1 can hide missed contradictions.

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
  the report and slides. We rescored the saved predictions with the official
  evaluator, checked sample quotations against their sources and compared the
  reported figures across the report and slides. A coding assistant also
  rewrote the supervised podcast draft and identified a missed assertion.
  Apertus checked the edited claims and the additional assertion against
  the booklet before recording.
- *Apertus v1.5* was used in the application to classify claims, select
  evidence, and draft and revise dialogue. We evaluated its predictions with
  the official evaluator and checked selected claims and quotations against
  the original booklet. The backend resolves quotations from the extracted
  source text using the passage IDs returned by the model.
- *Qwen TTS via LLMHub* generated the speaker audio from the transcript.
  The backend checks the audio format and measures the recording duration
  from the audio samples.
