# voting-nli

GenAI Challenge 2026: multilingual fact-checking of Swiss voting booklets,
followed by evidence-grounded, two-speaker dialogue and audio generation.

## Setup

Requires Python 3.11+ and uv. `.python-version` selects Python 3.11 to match
the course tooling. Run from this directory:

```sh
make setup
make test
make help
```

`make setup` installs locked dependencies and refreshes the CLI from local source.
It preserves extra installed tools, such as benchmark evaluation dependencies.
`make test` uses the current source and mocked services; no API credentials or
network calls are needed. `make help` shows the current source's CLI help.
Without Make, the equivalent setup command is
`uv sync --locked --no-editable --inexact --reinstall-package voting-nli`.

The CLI supports reference NLI and full-document PDF NLI with source-grounded
evidence using Apertus, plus dialogue and audio generation. Use the default
one-minute excerpt for quick checks or `podcast` for the complete on-demand pipeline.

For classification, copy `.env.example` to `.env` and configure `API_KEY` and
`BASE_URL`, or set those environment variables. `MODEL` optionally overrides
the default `swiss-ai/Apertus-v1.5-70B-thinking`. Configuration is loaded when a
model client is created, so importing the package does not require credentials.
Speech uses a separate `LLMHUB_API_KEY`; all settings can share the same `.env`.
Do not overwrite an existing `.env` when copying the example.

Run the installed CLI with `uv run --no-sync voting-nli`. Running without arguments
shows help; every command also has `--help` with examples and recovery instructions.
Help and version work without API credentials.

## Commands

For a local browser alternative, run `npm --prefix nli-ui install` once, then
`make ui` and open <http://127.0.0.1:8765>. The UI checks claims with original
page evidence and generates an 8–12-minute podcast, with
audio playback/download, a transcript, factual review and checkpoint resume.
It uses the same root `.env` as the CLI, reports configuration readiness and keeps
claim results and podcasts in a local history across restarts. Claim results can
be downloaded as JSON. See [nli-ui/README.md](nli-ui/README.md)
for details and the local-only hosting limits.

The ballot selector covers all four 2026 federal ballot dates and their 13
proposals, including the separate March cash initiative and counter-proposal.
The language selector changes the interface, voting source and spoken podcast
language together. German, French and Italian use official booklets. English
uses unofficial summaries based on the Federal Council's voting materials,
so claim checks in English cover the material in those summaries.

| Command | Input | Output |
| --- | --- | --- |
| `voting-nli -i cases.jsonl -o predictions.jsonl` | Reference or booklet cases in JSONL | Predictions in a JSONL file |
| `voting-nli check --pdf booklet.pdf --claim "Claim text"` | One PDF and one claim | A JSON prediction on stdout |
| `voting-nli podcast --pdf booklet.pdf --vote "Proposal name" --output-dir runs/podcast` | PDF and selected proposal | Automatically generated, verified script and 8–12-minute WAV |
| `voting-nli dialogue --pdf booklet.pdf --vote "Proposal name" --output-dir runs/excerpt` | PDF and selected proposal; optional `--full` | Draft, verification log and verified German transcript |
| `voting-nli audio --input runs/excerpt/verification.json --output runs/excerpt/excerpt.wav` | Verified dialogue log | WAV audio via LLMHub |

The starter and Docker evaluator pass `--input` and `--output` directly. The explicit
`batch` subcommand remains an alias. Both forms accept mixed booklet and reference cases.

Batch progress and completion messages go to stderr, keeping stdout available
for machine-readable output. Output directories are created automatically.
Existing predictions are replaced only after the whole batch succeeds; failures
and Ctrl+C preserve them. Input errors include the JSONL filename and line number.

Exit codes are `0` for success or help, `1` for input, configuration, model or
file errors, `2` for invalid command arguments, and `130` for Ctrl+C during a command.

## One-minute dialogue and audio

Generate an introductory excerpt for the civil-service proposal in the included
German booklet. Run from this directory after `make setup`:

```sh
uv run --no-sync voting-nli dialogue \
  --pdf data/booklets/2026_06_14_de.pdf \
  --vote "Änderung des Zivildienstgesetzes" \
  --output-dir runs/civil-service-excerpt

uv run --no-sync voting-nli audio \
  --input runs/civil-service-excerpt/verification.json \
  --output runs/civil-service-excerpt/excerpt.wav
```

`dialogue` uses the configured Apertus model to generate 4–8 alternating turns,
extract factual claims as verbatim spans from every turn, and retrieve relevant original
booklet passage IDs for each claim. Python validates the IDs and resolves their
original text/pages. Checks include up to two neighboring pages in either direction
to retain explanations split across pages; `verification_passage_ids` records the
exact context. The existing NLI/evidence code checks each claim against those
passages. Original dialogue context resolves references and attribution; it is never
supporting evidence. If extraction paraphrases a claim, Python checks that entire
original turn instead, so extraction cannot silently correct a spoken mistake or
change its meaning. Every assertion in that turn must be supported. A model-added
full stop at a source clause boundary is removed while copying the original span; words, numbers and units
are never rewritten. An entailed dialogue claim is checked
again against just its selected citations. If a citation is missing or the
citation check is neutral, the verifier can check one locally ranked passage
against the original claim. The new verdict must agree with the original
booklet verdict. A neutral booklet verdict or directly conflicting citation
cannot be overridden by retrieval. Each claim's `verification` record contains
the reason, original label and any retry page and verdict. These extra checks
apply to dialogue only.

Unsupported claims trigger up to two revisions. The verifier ranks booklet
sentences by character trigram overlap, using the surrounding turn for short
fragments. For one rejected sentence with a close source match (at least
90% character sequence similarity), it first tries replacing that sentence
directly. Otherwise the model selects a source ID from the candidates for the
affected turn. Python resolves the page and quote. Without a citation, the
replacement must be a shorter contiguous span of the original turn.
Previously supported statements in that turn must remain verbatim.

The log preserves `revision_candidates`, `revision_method` and `revision_sources`.
After each revision the entire section or excerpt is extracted and verified
again. If a claim belongs to a different turn, the extractor gets a repair
request. If extraction skips part of a revised explainer answer, the verifier
checks the whole answer. A source match alone cannot approve a claim.
Claim checks use up to four workers and completed results are
saved independently. A verification or API failure prevents finalization.

Each run requires a new output directory, preserving previous runs. Artifacts:

- `draft.json`: the original speaker turns.
- `verification.json`: source PDF path/hash, model responses and metrics, each draft/revision, extracted
  claims and their source-turn quotations, NLI labels, page evidence and metrics.
- `final-script.md`: written only after every extracted final claim is entailed
  and has source evidence.
- `excerpt.wav`: generated separately from the final turns in the verified log.

Use the log's status to choose the next step:

| Status | Meaning | Next step |
| --- | --- | --- |
| `verified` | Every extracted final claim passed NLI with evidence. | Render with `audio`. |
| `failed` | An API, format or file operation failed. | Inspect the error and repeat the dialogue command with `--resume` if a round was saved. |
| `needs_review` | Unsupported claims remain after two revisions. | Edit a copy of `draft.json`, then use `--draft edited-draft.json` with a new `--output-dir`. |

Resume requires the same PDF hash/path, proposal, model and verification method.
Completed checks are reused. If generation failed before a round was saved,
resume retries that draft. Existing runs are never overwritten without
`--resume`, and `needs_review` runs cannot resume. Edited drafts pass through the
same extraction, retrieval and verification steps; `--draft` and `--resume` are
mutually exclusive.

`verified` describes model-extracted claims checked against retrieved source
passages. If local recovery also finds no evidence, the claim stays neutral and prevents
approval; it does not prove the entire booklet omits the information. Extraction
can miss facts and NLI can be wrong. Review the transcript and evidence before
presenting it as fact-checked.

Invalid model JSON or validation errors get one format-repair attempt at each
generation, extraction, retrieval or revision step. Both responses and their
usage are retained in the log.

Audio uses LLMHub's OpenAI-compatible `/v1/audio/speech` endpoint with `qwen-tts`.
Add these settings to `.env` or your environment, using a key from
[LLMHub API keys](https://llmhub.infs.ai/api-keys):

```dotenv
LLMHUB_API_KEY=your-llmhub-key
LLMHUB_BASE_URL=https://api.llmhub.infs.ai/v1
```

These credentials are separate from the Apertus NLI settings. The URL is optional
and defaults to the value above. Both clients can read the same `.env` file.
No macOS speech tools or new dependencies are required, so audio also works on Linux.

The host uses **Ono_anna** and the explainer uses **Ryan**. LLMHub's available voices
are `default`, `Ono_anna`, `Ryan`, `Vivian` and `Eric`.
Speech is generated per turn as mono 16-bit PCM WAV at
24,000 Hz, with a quarter-second pause between turns. The JSON result on stdout
reports measured duration, model and voices. The one-minute target is approximate;
listen to the excerpt to assess pronunciation and pacing.

Completed speech segments are cached in `.speech-cache/` beside the WAV, keyed by
endpoint, model, voice, output format, sample rate and text. Local macOS recordings
are not reused. A new output filename can reuse the LLMHub segments
without repeating synthesis. Existing WAV outputs are never overwritten. The audio
command does not rerun dialogue generation or NLI. Speech requests have a 180-second
timeout and no automatic retries. If a request fails, rerun the same audio command;
completed turns remain cached and the final WAV is written only after every turn
succeeds. `runs/` is ignored by Git; preserve the selected
transcript, log and audio separately when preparing the assignment submission.

## On-demand podcast

The [verified German example](data/examples/verified-podcast/README.md) covers
the Sustainability Initiative. [Listen to the 8:26 episode](data/examples/verified-podcast/podcast.wav)
or [inspect the final dialogue and citations](data/examples/verified-podcast/review.html).
This supervised run used an edited draft and a supplemental check for one
sentence missed during extraction.

The CLI and browser generate ten sections, extract factual claims, verify them against the
booklet, revise unsupported turns and recheck them before synthesizing speech.
Choose the spoken language with `--language de|fr|it|en` (default `de`).

```sh
PYTHONPATH=src uv run --no-sync python -m voting_nli podcast \
  --pdf data/booklets/2026_06_14_de.pdf \
  --vote "Änderung des Zivildienstgesetzes" \
  --output-dir runs/generated-podcast
```

The run produces `final-script.md`, `verification.json` and `podcast.wav`.
Individual section logs preserve earlier drafts, corrections and source evidence.
The audio renderer checks the measured duration before publishing the WAV.
Repeat with `--resume` after a service interruption to reuse completed verification
and cached speech. The browser uses the same verification and recording workflow.
The HTML review shows the final claims and their booklet citations. Older advisory
recordings remain available in history. Start a new job to verify before recording.

## Reference NLI

Run a reference-only example with:

```sh
uv run --no-editable voting-nli --input data/examples/reference_cases.jsonl --output runs/predictions.jsonl
```

## Booklet NLI

Run the mixed batch example after placing the German booklet for 22 September 2024
at `data/booklets/2024_09_22_de.pdf`:

```sh
uv run --no-editable voting-nli --input data/examples/cases.jsonl --output runs/booklet-predictions.jsonl
```

An input JSONL file can mix reference and booklet cases. Each case must contain
exactly one of `reference` or `booklet`, an `id` and a `claim.text`. The optional
`vote` name is passed to the classifier as proposal context. Booklet paths resolve
relative to the input JSONL file; absolute paths also work. For example,
`booklets/example.pdf` in `/data/cases.jsonl` resolves to `/data/booklets/example.pdf`.
Predictions preserve case IDs, labels and per-case metrics. Booklet pages retain
their 1-based PDF page numbers, including gaps for blank pages.

Task A uses `scoped` mode by default in batch and single-PDF checks. It looks
for more precise quotes from the named proposal using PDF bookmarks or
printed headings. It verifies a competing
verdict against the quoted excerpts before using it. Pass `--vote` with the
booklet’s proposal title for a single-PDF scoped check. See the
[scoped evidence evaluation](evaluation/evidence-pipeline/README.md). Pass
`--booklet-mode joint` to send the numbered passages once and request a
JSON verdict and supporting passage IDs, with one retry for an invalid response.
The [joint-mode benchmark](evaluation/joint-booklet/README.md) compares cost
and accuracy.

```sh
uv run voting-nli --booklet-mode joint --input cases.jsonl --output predictions.jsonl
```

After the initial full-booklet verdict, the checker selects up to five source
passages for entailment (`0`) or contradiction (`2`). Python resolves the
selected passage IDs to verbatim text and 1-based PDF page numbers; the model does not generate quotations. Passages
stay within a page and contain at most 5,000 characters. Neutral and reference-only
predictions keep `evidence: []`. When a claim explicitly cites the summary and the
proposal title matches its heading, the booklet checker can include a verbatim
summary paragraph alongside the model-selected evidence. It keeps the first four
quotes and uses at most five in total. This step runs locally.
A cross-language summary claim can also match recurring wording from the cited
source passages. When a slot is still available, the checker can append one
verbatim excerpt from a cited page or a page within two pages of it.
See the [paired Hit@5 evaluation](evaluation/nearby-evidence/README.md).

An evidence item has this shape:

```json
{"page": 3, "text": "Verbatim text extracted from this PDF page."}
```

JSON selections may be plain or wrapped in a Markdown code block; ID strings
and objects containing only an `id` are accepted. Invalid or empty selections
get one repair attempt with the rejected response and validation
error. A second failure reports the validation error and a preview of the last
response.
A failure discards the temporary batch output and preserves existing predictions.
Per-case metrics include classification, evidence selection and any repair call;
unavailable token counts remain `null`. The additional calls increase cost and
latency. Source membership guarantees quotation provenance, but relevance and
coverage still require evaluation. Textless PDFs need OCR before use.

Model calls use a 180-second timeout per attempt and up to two automatic retries
(three attempts total), using the SDK's backoff for transient transport and server
failures. A retry repeats only the failed API request: an evidence-selection timeout
does not repeat successful classification, and completed claim checks stay cached.
Permanent request/authentication errors and invalid model output are not transport
retries. The existing one-attempt format repair remains separate.

If the retry budget is exhausted, the error names the stage and underlying timeout
type, such as `evidence selection` and `ReadTimeout`; the run is checkpointed and
audio remains blocked. A later `--resume` reuses completed work. The reported
inference time includes retries and backoff; token counts cover successful responses
only, so timed-out attempts may incur additional unreported usage. Speech requests
retain their separate timeout/cache behavior described above.
Progress messages go to standard error; final JSON remains on standard output.

The direct PDF command is also available:

```sh
uv run --no-editable voting-nli check --pdf data/booklets/2026_06_14_de.pdf --claim "Die Volksabstimmung findet am 14. Juni 2026 statt."
```

## Run and score a benchmark

To reproduce the report without calling Apertus, follow the
[offline scoring instructions](evaluation/benchmark-finish/README.md#re-score-without-inference).
The report compares saved predictions on 89 public claims across all nine
language pairs. The examiners supply separate unseen cases.

For a new run, complete `make setup` and configure Apertus as above. Prepare
the first ten rows of the public v1.1 dataset for a quick check. This replaces
the two JSONL files in `data/`. Each row yields a booklet case (Task A) and
a reference-passage case (Task B). The first ten rows are not a balanced sample.

```sh
uv pip install rapidfuzz scikit-learn
uv run --no-sync python -m voting_nli.evaluation.prepare_cases --limit 10 --download-booklets
```

Choose **one** workflow below. Both run inference on the same inputs.

### Predict, then score

The prediction CLI reads `data/cases.jsonl` and the Task A PDFs in `data/booklets/`.
Only the scorer needs `expected-labels.jsonl`, which contains the correct labels
and gold passages for non-neutral claims. It matches predictions to these answers
by case ID. Repeat just the second command to rescore saved predictions offline.

```sh
uv run --no-sync voting-nli --input data/cases.jsonl --output runs/manual/predictions.jsonl
uv run --no-sync python -m voting_nli.evaluation.evaluate \
  --cases data/cases.jsonl --expected data/expected-labels.jsonl \
  --predictions runs/manual/predictions.jsonl --json runs/manual/scores.json
```

### Predict and score in one resumable run

```sh
uv run --no-sync python -m voting_nli.evaluation.run_benchmark \
  --output-dir runs/nli-benchmark
```

The runner validates the case and gold IDs, runs the same classifier, then calls
`evaluate.py` automatically. A new run needs a new output directory. It saves
the scoring inputs, `predictions.jsonl`, `failures.jsonl` and `scores.json`.
Repeat the command with `--resume` to reuse successful predictions and retry
unfinished cases. For other datasets, including existing runs prepared under
`data/benchmarks/`, pass `--cases` and `--expected` explicitly. Use
`--booklets-dir` when PDFs are stored separately.

### Read the scores

`scores.json` reports label Macro-F1 separately for A and B. Task A Hit@5 is
the share of gold entailment and contradiction cases where one of the first
five quotes matches the gold passage. Missing predictions count as errors.
HackApertus Q&A slide 16 lists a Task B competition minimum of **0.75**.
The supplied evaluator uses **0.70** for its pass indicator. This difference
does not change Macro-F1. Neither value determines the course grade on its own.

### Task A classification experiments

Scoped `batch`, `check` and benchmark runs default to classifier A. The optional
`--classification-variant G` requires an explicit conflict and protects an
initial neutral verdict when the proposal check suggests a contradiction.
The [239-claim experiment](evaluation/neutral-classification/README.md) explains
the trade-offs and intermediate variants. Both classifiers used `--evidence-rag`
in that comparison. This flag controls citation selection independently.

### Proposal-first experiment

Use `--booklet-mode proposal-first` with the batch CLI, `check` or
`run_benchmark` to try a smaller initial context for Task A. Include the
proposal title (`--vote` for a single PDF). The classifier locates the
proposal using bookmarks or printed headings. It accepts entailment or
contradiction only when a separate check of the cited excerpts agrees.
A missing scope, neutral verdict, failed proposal check or unconfirmed
verdict triggers full-booklet inference without another proposal pass.
The fallback pays for both attempts. A convincing but incomplete quotation
can still bypass the full booklet.

The default remains `scoped`. Proposal-first uses classifier A and supports
`--evidence-rag` after the verdict. Task B remains unchanged. For a fresh
benchmark, use a separate run directory for each mode. The proposal-first
runner writes per-case decisions and fallback reasons to `proposal-traces.json`.

### Optional local evidence retrieval

Install the retrieval dependencies with `uv pip install sentence-transformers rank-bm25`.
Pass `--evidence-rag` to the scoped batch, single-booklet check, or benchmark command.
In the browser, the additional citation search is selected by default when these
dependencies are available and can be turned off in the claim-check form.
The first use downloads a pinned multilingual E5 model. Booklet indexing and search
run on the CPU, with model files and vectors cached under `runs/rag-cache/`.
Apertus can select one additional verbatim quote after the scoped verdict is final.
The first four quotes are preserved. A failed or abstaining selection keeps the
original citations.

For a paired comparison, pass `--baseline-predictions /path/to/predictions.jsonl`
with `--evidence-rag` and the original cases and gold labels. The runner reuses the
saved verdicts and response coverage, then writes both prediction and score files,
`rag-candidates.jsonl` with the shortlist and selector outcome, and
`rag-comparison.json` with Recall@20, paired Hit@5 changes and additional usage.

### Compare browser claim modes

The browser offers **Belegsuche zuerst** as an alternative to the scoped check.
For a paired comparison, run the benchmark on the same cases and PDFs with
`--web-mode scoped --evidence-rag` and `--web-mode retrieval-first` in separate
output directories. These runs use the browser's model time limits and save
`scores.json` and `latency.json`, including failed attempts. PDF loading and
initial embedding model setup occur before per-case timing.

## Structure

- `src/voting_nli/`: application code, starting with the CLI.
- `src/voting_nli/dialogue/`: dialogue workflow, prompts and speech rendering.
- `src/voting_nli/nli/`: reference/booklet inference and its CLI commands.
- `tests/`: automated checks using Python's standard-library unittest.
- `data/booklets/`: original voting booklets and unofficial English summaries.
- `data/benchmarks/`: saved public samples and selection manifests.
- `evaluation/`: archived predictions, scores and experiment instructions.
- `runs/`: generated predictions, evidence logs, scripts and audio (ignored by Git).
- `docs/report/`: report, architecture diagrams and presentation.

## Reading the code

The [project report](docs/report/project-report.pdf) traces a claim from input to
page evidence, compares the CLI and browser podcast workflows, and explains
the benchmark results and a claim correction. The [Typst source](docs/report/project-report.typ)
and the [presentation with live demo notes](docs/report/voting-nli-presentation-draft.pptx)
are included alongside the PDF.

The command flow is `main → args.handler(args)`. Each feature registers its own
arguments and handler through `add_commands(commands)`.

- `cli.py` builds the shared parser, calls the two feature registration functions,
  dispatches the selected handler and reports shared errors. `main(argv)` also
  accepts argument lists directly for tests and embedded use.
- `nli/cli.py` owns the `batch` and `check` arguments, handlers and JSON prediction
  output. Its batch flow is `load_cases → classify_batch → Classifier.classify_with_evidence`.
- `dialogue/cli.py` owns the `dialogue` and `audio` arguments, handlers and JSON
  results. A command selects its handler with argparse's `set_defaults(handler=...)`.
- `cases.py` validates JSONL input and loads reference text or page-marked PDF
  text into `Case` records, retaining booklet passages for evidence selection.
  `read_booklet` returns a `Booklet` with `reference` and `passages` fields.
- `nli/classifier.py` classifies claims, selects and validates evidence IDs, and resolves
  quotations from stored passages. `Classifier.classify` remains label-only.
- `model.py` calls Apertus and records token usage and timing.
- `config.py` defines environment settings, loaded by `Model` when needed.
- `dialogue/workflow.py` owns the workflow: validate input or checkpoint, extract claims,
  retrieve passages, check pending claims, then finalize or revise. `_verify_round`
  owns concurrency and checkpoint writes; `_load_failed_run` validates resume data.
- `dialogue/prompts.py` contains the draft, extraction, retrieval and revision
  prompts. Edit wording here without changing workflow or checkpoint logic.
- `dialogue/podcast.py` defines the full podcast's section plan, reuses the excerpt
  workflow per section and combines verified results with unique turn/claim IDs.
- `dialogue/pipeline.py` runs the shared verification and speech workflow for the browser
  and CLI, recording checkpoints and enforcing the 8–12-minute duration limit.
- `dialogue/review.py` renders the final verification results as an HTML transcript
  with citations and retains support for older advisory review data.
- `dialogue/transcript.py` separates speech-structure validation from the verification
  gate used by the strict audio command. It checks claim labels, original turn text, evidence and coverage.
- `dialogue/audio.py` loads verified turns, obtains cached or generated PCM frames,
  then joins them with pauses into a WAV. `_speech_frames` owns caching and API calls;
  `_read_pcm_frames` owns audio-format checks. `MODEL`, `VOICES` and `SAMPLE_RATE`
  define the speech settings.

All input cases and PDFs are loaded before opening the output file, so invalid
inputs cannot truncate existing predictions. Booklet paths are also checked to
prevent overwriting a source PDF.

## Development

Start with `make test` and `make help`; both always run the files in `src/`.
To run another command directly from source without reinstalling:

```sh
PYTHONPATH=src uv run --no-sync python -m voting_nli dialogue --help
```

The test target uses standard-library unittest with placeholder credentials and
mocked model calls. Its underlying command is:

```sh
API_KEY=test BASE_URL=https://example.invalid MODEL=test PYTHONPATH=src \
  uv run --no-sync python -m unittest discover -s tests -v
```

After editing source, `make setup` refreshes the installed `voting-nli` command.
The non-editable install also works in restricted environments where editable
imports fail. Existing commands and speech-cache keys retain their formats. The new
verification protocol requires fresh dialogue/podcast runs; the separate `audio`
command can still read previously verified transcripts.

## Implementation order

1. Reference NLI with Apertus v1.5 and the official challenge I/O adapter.
2. Page-aware PDF extraction, evidence retrieval and booklet NLI.
3. Excerpt and complete section-based podcast generation with claim verification.
4. Evaluate speech pronunciation, pacing and dialogue quality.
5. Evaluation results, report and live demonstration.

Both official NLI tasks and dialogue verification share the same NLI code.
Add modules as each step is implemented.
