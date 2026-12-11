#set document(title: "Checking Claims in Swiss Voting Booklets")
#set page(paper: "a4", margin: (x: 24mm, y: 21mm), numbering: "1")
#set text(lang: "en", size: 11pt)
#set par(justify: false, leading: 0.65em)
#set heading(numbering: "1.")

#align(center)[
  #text(size: 20pt, weight: "bold")[Checking Claims in Swiss Voting Booklets] \
  #v(0.25em)
  GenAI Challenge 2026
]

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

#let step(body) = block(
  width: 100%,
  inset: (x: 7pt, y: 7pt),
  radius: 3pt,
  fill: rgb("#eef3f7"),
  align(center, body),
)
#let arrow = align(center, [↓])

#figure(
  grid(
    columns: (1fr, 1fr),
    column-gutter: 12pt,
    row-gutter: 4pt,
    step([*Stage 1 · Claim checking*]),
    step([*Stage 2 · Verified dialogue*]),
    step([Claim + reference (B) or booklet (A)]),
    step([Booklet + selected proposal]),
    arrow, arrow,
    step([Apertus NLI classifier]),
    step([Draft → extract claims → check with Stage 1]),
    arrow, arrow,
    step([Verdict + page quotations for supported or contradicted booklet claims]),
    step([Revise and recheck flagged claims → final transcript → WAV]),
  ),
  caption: [The two stages share the Apertus NLI classifier. The dialogue path shown verifies the script before speech synthesis.],
) <architecture>

#pagebreak()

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

#pagebreak()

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
quote selection on the development sample. We still need to check the gain
on fresh cases.

The table shows macro-F1 as Task A / Task B, with sample size in parentheses.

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

Task B correctly identified 12 of 30 neutral cases. Of the remaining 18,
16 were labelled contradiction and two timed out. In one case, the claim
was about a CHF 22 minimum wage and the reference was about synthetic
pesticides. The reference was unrelated, so the correct label was neutral.
Across both tasks, the evaluator reported a mean of 24,409 input tokens,
392 output tokens and 25.86 seconds of model request time per expected case.
Missing predictions contributed zero to those averages. This timing also
excludes local work such as PDF parsing.

== Stage 2 · Dialogue and audio

We generated a German two-speaker episode about the proposed amendment to
the Civil Service Act. The saved WAV was 8 minutes and 22 seconds long, within
the required 8–12 minutes. The advisory review checked 48 extracted claims.
It labelled 46 as entailment, one as neutral and one as contradiction.
The recording and its transcript were saved before the review, so both
flagged claims are still in that version.

We tested the revision step separately on the opening section of a strict
verification run. The first draft said that a person who switched to civil
service after their second refresher course had 43 additional days to serve.
The first check returned neutral. Page 26 of the booklet gives 122 civil
service days for that example. The figure of 43 refers to remaining military
service after the fourth refresher course. The revised dialogue dropped the
43-day figure and explained that the proposal would set a minimum of 150
days, while some people currently serve considerably fewer days. The next
check labelled the revised claims as entailment and cited page 26.

We still need a full-length recording made from a script that passed strict
verification, plus a manual review for claims the extractor missed.

= Limitations

*Benchmark coverage.* We evaluated 90 public rows. Some language pairs had
only five cases, so a few errors can change their scores substantially.
We also tested the evidence selector on the same cases that helped us
identify the problem. A larger, separate sample would give us a better
estimate of how well both stages of claim checking generalize.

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

= AI usage declaration

- *Codex* 
- *Apertus v1.5* was used in the application to classify claims, select
  evidence, and draft and revise dialogue. We evaluated its predictions with
  the official evaluator and checked selected claims and quotations against
  the original booklet. The backend resolves quotations from the extracted
  source text using the passage IDs returned by the model.
- *Qwen TTS via LLMHub* generated the speaker audio from the transcript.
  The backend checks the audio format and measures the recording duration
  from the audio samples.
