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
evidence using Apertus, plus German dialogue and audio generation. Use the default
one-minute excerpt for quick checks or `podcast` for the complete on-demand pipeline.

For classification, copy `.env.example` to `.env` and configure `API_KEY`,
`BASE_URL` and `MODEL`, or set those environment variables. For Apertus, use
`swiss-ai/Apertus-v1.5-70B-thinking` as the model. Configuration is loaded when a
model client is created, so importing the package does not require credentials.
Speech uses a separate `LLMHUB_API_KEY`; all settings can share the same `.env`.
Do not overwrite an existing `.env` when copying the example.

Run the installed CLI with `uv run --no-sync voting-nli`. Running without arguments
shows help; every command also has `--help` with examples and recovery instructions.
Help and version work without API credentials.

## Commands

For a local browser alternative, run `npm --prefix prototype install` once, then
`make ui` and open <http://127.0.0.1:8765>. The UI checks claims with original
page evidence and generates a German podcast of at least eight minutes, with
audio playback/download, a transcript, factual review and checkpoint resume.
It uses the same root `.env` as the CLI. See [prototype/README.md](prototype/README.md)
for details and the local-only hosting limits.

| Command | Input | Output |
| --- | --- | --- |
| `voting-nli batch -i cases.jsonl -o predictions.jsonl` | Reference or booklet cases in JSONL | Predictions in a JSONL file |
| `voting-nli check --pdf booklet.pdf --claim "Claim text"` | One PDF and one claim | A JSON prediction on stdout |
| `voting-nli podcast --pdf booklet.pdf --vote "Proposal name" --output-dir runs/podcast` | PDF and selected proposal | Automatically generated, verified script and 8–12-minute WAV |
| `voting-nli dialogue --pdf booklet.pdf --vote "Proposal name" --output-dir runs/excerpt` | PDF and selected proposal; optional `--full` | Draft, verification log and verified German transcript |
| `voting-nli audio --input runs/excerpt/verification.json --output runs/excerpt/excerpt.wav` | Verified dialogue log | WAV audio via LLMHub |

Batch progress and completion messages go to stderr, keeping stdout available
for machine-readable output. Output directories are created automatically.
Existing predictions are replaced when the batch completes. A batch that stops
with an error or Ctrl+C preserves them. Input errors include the JSONL filename
and line number.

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
again against just its selected citations; disagreement is conservatively treated as
unsupported. These extra checks apply to dialogue, leaving Tasks A/B unchanged.
Neutral or contradicted assertions trigger revision,
followed by fresh extraction and verification of the entire excerpt. Two revision
rounds are allowed. Claim checks use up to four workers and completed results are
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
passages. Missing retrieval is conservatively recorded as neutral and prevents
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

The normal flow is booklet and proposal → complete dialogue → speech → measured
minimum duration → advisory factual review. The recording is generated before any
claim extraction or NLI calls. Rejected claims and checking failures never prevent
publication, and the review never rewrites the recorded text.

```sh
PYTHONPATH=src uv run --no-sync python -m voting_nli podcast \
  --pdf data/booklets/2026_06_14_de.pdf \
  --vote "Änderung des Zivildienstgesetzes" \
  --output-dir runs/generated-podcast
```

Both model settings and `LLMHUB_API_KEY` are checked before generation. The ten
sections cover introduction, background, current law, proposed changes, practical
implications, arguments for and against, official recommendations, caveats and a
recap. Earlier dialogue is supplied as context. Word targets guide generation;
a section outside the previous 90–200-word limit is still usable. Speaker order,
turn IDs, non-empty plain speech and valid audio remain required.

The recording must contain at least 480 seconds, measured from exact PCM sample
counts. If it is short, the pipeline adds substantive follow-up dialogue and
renders the extended script using the existing speech cache. Earlier turns are
preserved and their speech is reused. A slightly longer recording is accepted;
the pipeline never pads or changes playback speed to meet the minimum.

The output directory contains:

- `podcast.wav`: complete recording, available before review starts.
- `draft.json`: the exact recorded turns, source identity and section mapping.
- `final-script.md`: the original transcript with section headings.
- `review.html`: transcript highlights and source quotations, linked to the recording.
- `review.json`: extracted claims, NLI labels, evidence, metrics and incomplete checks.
- `pipeline.json`: stage, generation calls, measured durations and final artifact paths.
- `.speech-cache/`: validated speech segments reused after interruptions or extensions.
- `speech-*.wav`: intermediate short recordings retained if more dialogue was needed.

Highlights distinguish **contradicted** (source conflicts), **unsupported**
(sufficient support was not found), and **unchecked** (the check did not finish).
Missing evidence is not proof that a statement is false. These automated findings
are advisory and may be wrong. Post-recording extraction and checking use the
existing verbatim-span validation, full-booklet NLI and source evidence checks.
There are no automatic factual revisions in the `podcast` flow.

Repeat the same command with `--resume` after a generation/speech failure or an
incomplete review. Completed sections, speech and successful checks are reused.
Review retries leave the recording and its transcript unchanged. A completed
recording has pipeline status `complete` even if `review_status` is `partial` or
`failed`; incomplete checks remain visible in the report. A fully completed resume
makes no new paid calls. PDF, proposal, model and speech settings must match, and
changing a transcript after speech generation requires a new output directory.
Older verification-first runs require a new output directory for this pipeline.
An operating-system file lock prevents two processes from writing the same run.
External service outages can still interrupt generation or speech; completed work
is checkpointed for resumption.

The separate `dialogue`, `dialogue --full` and `audio` commands retain their strict
verification workflow. They require supported claims before rendering verified
excerpts or podcasts. Their verification logs remain distinct from an advisory
`review.json`; a draft is never relabelled as verified to bypass those checks.

**Syntax change:** batch processing now requires the `batch` command. Update
existing scripts from `voting-nli --input ... --output ...` to
`voting-nli batch --input ... --output ...`.

## Reference NLI

Run a reference-only example with:

```sh
uv run --no-editable voting-nli batch --input data/examples/reference_cases.jsonl --output runs/predictions.jsonl
```

## Booklet NLI

Run the included German 2026 booklet example with:

```sh
uv run --no-editable voting-nli batch --input data/examples/booklet_cases.jsonl --output runs/booklet-predictions.jsonl
```

An input JSONL file can mix reference and booklet cases. Each case must contain
exactly one of `reference` or `booklet`, an `id` and a `claim.text`. The optional
`vote` name is passed to the classifier as proposal context. Booklet paths resolve
relative to the input JSONL file; absolute paths also work. For example,
`booklets/example.pdf` in `/data/cases.jsonl` resolves to `/data/booklets/example.pdf`.
Predictions preserve case IDs, labels and per-case metrics. Booklet pages retain
their 1-based PDF page numbers, including gaps for blank pages.

For booklet entailment (`0`) and contradiction (`2`), a second Apertus call selects
1–5 source passages. Python resolves the selected passage IDs to verbatim text
and 1-based PDF page numbers; the model does not generate quotations. Passages
stay within a page and contain at most 5,000 characters. Neutral and reference-only
predictions keep `evidence: []`. An evidence item has this shape:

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
retries. The batch and check commands retry an invalid NLI label once and include
both calls in successful prediction metrics. Evidence-format repair also allows
one additional attempt.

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

## HackApertus benchmark

Run the benchmark from this repository using the bundled HackApertus scripts.
The `batch` command accepts the generated JSONL directly and uses the Apertus
credentials from Setup. The scorer dependencies are in the `benchmark` group.
[HackApertus starter repository](https://gitlab.com/ifsoftware/hackapertus-starter)

```sh
benchmark_dir=data/benchmarks/smoke
run_name=nli-smoke

uv run --locked --no-editable python -m voting_nli.prepare_cases \
  --task both --limit 2 --download-booklets --output-dir "$benchmark_dir"

uv run --locked --no-editable voting-nli batch --allow-missing-evidence --skip-invalid-labels \
  --input "$benchmark_dir/cases.jsonl" --output "runs/$run_name-predictions.jsonl"

uv run --locked --no-editable --group benchmark python -m voting_nli.evaluate \
  --predictions "runs/$run_name-predictions.jsonl" \
  --expected "$benchmark_dir/expected-labels.jsonl" \
  --cases "$benchmark_dir/cases.jsonl" --json "runs/$run_name-score.json"
```

For the full public v1.1 benchmark, set `benchmark_dir=data/benchmarks/v1.1` and
`run_name=nli-v1.1`, then omit `--limit 2` from preparation. Keep the generated
cases and gold labels from the same preparation run. Give the prediction
command only the case file.

After preparing v1.1, generate the balanced sample with the first case in each
task, language pair and gold label combination.

```sh
uv run --locked --no-editable python scripts/sample_benchmark.py \
  --source-dir data/benchmarks/v1.1 --output-dir data/benchmarks/balanced
```

Run the prediction and scoring commands above with
`benchmark_dir=data/benchmarks/balanced` and `run_name=nli-balanced`.

The score report gives macro-F1 for each task, evidence Hit@5 for Task A, scores
for each source-to-claim language pair, and mean tokens and model latency per
case. For separate usage figures, prepare and run each task with `--task A` or
`--task B` in its own directory. Record the model, starter revision and dataset
revision with the results. HackApertus final scoring uses a private held-out set.

`--allow-missing-evidence` keeps the predicted label and model usage when both
evidence selections are invalid or empty. The scorer can assess label accuracy
and count the missed evidence independently.

`--skip-invalid-labels` logs the case ID if both label responses are invalid and
continues with the remaining cases. Keep all cases in the gold file so the
scorer counts skipped predictions as errors.

The initial 54-case live results include token usage and representative errors.
[Benchmark report](report/nli-benchmark.md)

## Structure

- `src/voting_nli/`: application code, starting with the CLI.
- `src/voting_nli/dialogue/`: dialogue workflow, prompts and speech rendering.
- `src/voting_nli/nli/`: reference/booklet inference and its CLI commands.
- `tests/`: automated checks using Python's standard-library unittest.
- `data/booklets/`: voting booklet PDFs, including the checked-in German example.
- `data/benchmarks/`: official evaluation inputs (ignored by Git).
- `runs/`: generated predictions, evidence logs, scripts and audio (ignored by Git).
- `report/`: report, architecture diagram and evaluation summaries.

## Reading the code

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
- `dialogue/pipeline.py` generates the full draft, renders and measures speech, extends
  short recordings, then starts advisory review. It checkpoints completed work.
- `dialogue/review.py` checks the recorded text once, preserves partial results and
  writes an escaped HTML transcript with contradicted, unsupported and unchecked highlights.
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
