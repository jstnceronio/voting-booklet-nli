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
    alt: "Task A parses the PDF, checks the full booklet, and checks the named proposal when its pages can be found. A competing non-neutral verdict must be confirmed using only its cited excerpts. Python returns the verdict and resolves up to five quotations to their source pages.",
  ),
  caption: [Task A checks the full booklet, then rechecks competing verdicts against the cited excerpts.],
) <architecture-task-a>

#figure(
  image(
    "architecture/task-b.svg",
    width: 100%,
    alt: "Task B gives Apertus a claim and a reference passage. Python trims the response and accepts only 0 for entailment, 1 for neutral, or 2 for contradiction. An invalid response raises an error.",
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

The classifier uses Apertus v1.5. In our benchmark runs we configured it to use
`swiss-ai/Apertus-v1.5-70B-thinking`. Task B sends the supplied reference passage
and claim directly to the model. Task A first extracts the text and page
boundaries from the PDF with PyMuPDF. It then sends the full booklet text and the
claim to the same classifier. The prompt allows the claim and source to be in
different languages and asks the model to use only the supplied source. The
backend checks that the reply is one of the three allowed labels.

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

== Stage 1 · Claim classification and evidence

We used the official HackApertus evaluator on a fixed sample of 90 of the
1,488 public rows in version 1.1 of the Swiss voting booklet dataset. We
sampled 10 rows for each combination of claim language (German, French or
Italian) and gold label. We ran the same rows as Task A and Task B, for
180 cases in total. The model returned 174 predictions. Five requests timed
out and one response failed validation. The evaluator counted all six missing
predictions as wrong.

#table(
  columns: (1fr, auto, auto, auto, auto),
  inset: 6pt,
  align: (left, right, right, right, right),
  table.header([*Task*], [*Cases*], [*Macro-F1*], [*Accuracy*], [*Missing*]),
  [A · Full booklet], [90], [0.819], [80%], [4],
  [B · Reference passage], [90], [0.787], [80%], [2],
)

The baseline Task A Hit\@5 was 50% (30 of 60 eligible cases). This metric
counts cases where at least one of the first five quotes matches a gold
passage. We applied the shorter excerpt selector to the saved Task A
predictions and scored them again. Hit\@5 rose to 65% (39 of 60), with
the same labels and no additional model calls. This measures the change in
quote selection on the development sample. On 36 held-out rows, adding excerpts raised Hit\@5 from 10/24 to 11/24
eligible cases. For the 14 eligible cross-language cases it stayed at 4/14.
Both formats used the same model responses.

#block(sticky: true)[The table shows macro-F1 as Task A / Task B, with sample size in parentheses.]

#table(
  columns: (auto, 1fr, 1fr, 1fr),
  inset: 4pt,
  table.header([*Source*], [*German claim*], [*French claim*], [*Italian claim*]),
  [German], [0.811 / 0.722 (11)], [0.556 / 0.822 (6)], [0.244 / 1.000 (8)],
  [French], [0.855 / 0.791 (14)], [0.933 / 0.590 (13)], [0.639 / 0.539 (12)],
  [Italian], [1.000 / 1.000 (5)], [1.000 / 0.852 (11)], [1.000 / 0.786 (10)],
)

German sources with Italian claims gave the lowest Task A score, but the
same pair scored 1.000 in Task B. With eight cases, this needs a larger sample.

Across both tasks, the evaluator reported a mean of 24,409 input tokens,
392 output tokens and 25.86 seconds of model request time per expected case.
Missing predictions contributed zero to those averages. This timing also
excludes local work such as PDF parsing.

== Retrieving evidence from the proposal summary

The excerpt selector could only shorten passages Apertus had already selected.
When a claim explicitly cites the summary, we now search for a summary heading
followed by the proposal’s source-language title. If exactly one heading matches,
we rank its paragraphs by the three-character sequences they share with the claim
and with the model’s first quotation. That quotation supplies vocabulary in the
booklet’s language when the claim is in another language.

#block(width: 100%, breakable: false, inset: 9pt, radius: 3pt, fill: rgb("#eef3f7"))[
  *Selecting a summary quotation* · `_summary_evidence` in `nli/classifier.py`
  #v(3pt)
  #set text(size: 9pt)
  ```python
  if source_match < 0.18 or claim_match < (0.15 if shares_number else 0.23):
      continue
  score = source_match + claim_match
  if score > best_score:
      best = {"page": page, "text": text}
      best_score = score
  ```
]

The code requires overlap with both texts and relaxes the claim threshold when
the paragraph and claim share a number. The best qualifying paragraph can take
one of the five evidence slots, preserving the first four existing quotes.
The backend copies the paragraph and its PDF page directly from the booklet.

*On 36 fresh, balanced Task A cases, Hit\@5 rose from 37.5% to 45.8%
(+8.3 percentage points).* Two of the 24 eligible claims gained a matching
quotation and none lost one. One recovered passage explicitly states that at
least 10% of newly built homes nationwide should belong to nonprofit developers.
Both selectors used the same saved model responses, so the change required no
additional model calls. Macro-F1 remained 0.772. The official scorer included
the two missing predictions.

#table(
  columns: (1fr, auto, auto),
  inset: 4pt,
  align: (left, right, right),
  table.header([*Task A sample*], [*Excerpts*], [*With summary retrieval*]),
  [Development], [39/60], [45/60],
  [Previous holdout used to diagnose misses], [11/24], [14/24],
  [Fresh balanced sample], [9/24], [11/24],
  [Fresh summary claims only], [0/18], [7/18],
)

The denominators count gold entailment and contradiction cases. The last sample
deliberately selects claims that cite a summary. It measures the rule on its
intended use case. Both fresh samples use new claims from known booklets.
Case lists, predictions and reproduction instructions are in
`evaluation/summary-evidence/`.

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

We still need a full-length recording made from a script that passed strict
verification, plus a manual review for claims the extractor missed.

== Where Apertus fell short

*An unrelated reference produced a contradiction verdict.*
On the original Task B sample, Apertus correctly identified 12 of 30 neutral
claims. It called 16 contradictions. Two requests timed out. One claim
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
The section log records both versions under turn `t004`, rounds 0 and 1.

*The recording overstated who would lose access to civil service.*
In turn `t036` of the separate 8:22 episode, the explainer said medical
students could no longer do civil service. Page 27 restricts placements
that require a medical, dental or veterinary degree and explicitly permits
service in another field. The advisory reviewer correctly flagged the
statement as contradiction (claim `c020`, pages 25–27). Because this run
reviewed the script after recording, the overstatement is still audible.
The transcript and finding are in `runs/podcast-20261201-04/`.

= Limitations

*Benchmark coverage.* The main comparison used 90 public rows. Some language pairs had
only five cases, so a few errors can change their scores substantially.
The later evidence evaluations excluded earlier rows, but booklets could recur
across samples. Performance on unseen booklets
remains an open question.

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
  against the saved evaluator output.
- *Apertus v1.5* was used in the application to classify claims, select
  evidence, and draft and revise dialogue. We evaluated its predictions with
  the official evaluator and checked selected claims and quotations against
  the original booklet. The backend resolves quotations from the extracted
  source text using the passage IDs returned by the model.
- *Qwen TTS via LLMHub* generated the speaker audio from the transcript.
  The backend checks the audio format and measures the recording duration
  from the audio samples.
