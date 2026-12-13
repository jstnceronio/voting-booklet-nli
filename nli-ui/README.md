# voting-nli browser interface

A React and shadcn/ui browser alternative for **claim checking** and **podcast generation**.
Both use the same Python services and root `.env` as the CLI. The interface covers
all 13 proposals across the four 2026 Swiss federal ballots. Select a ballot
date and language before choosing a proposal. German, French and Italian use
the official booklets, and English uses unofficial summaries. Batch processing,
strict verified dialogue and standalone audio remain available through the CLI.

## Run locally

From the repository root:

```sh
make setup
npm --prefix nli-ui ci
make ui
```

Open http://127.0.0.1:8765. `make ui` builds the frontend and serves the UI and API
from one local Python process. Stop it with Ctrl+C. The interface reports missing
configuration before a job starts; API credentials are never sent to the browser.

Set `API_KEY`, `BASE_URL` and `MODEL` in the root `.env`. Podcasts additionally need
`LLMHUB_API_KEY`; `LLMHUB_BASE_URL` is optional. Readiness means the local settings
and source PDF are present, not that an external service has accepted the credentials.
Requests use the configured services and may incur API costs.

## Use the interface

**Check a claim.** Choose the proposal, enter one concrete statement and select
**Behauptung prüfen**. Example buttons only fill the input. The result distinguishes
supported, unsupported and contradicted claims, with original quotations and page
links. Select **Seite … im Büchlein ansehen** to open and scroll to the quoted
passage, highlighted in yellow. Markings follow the selected quotation and scale
with zoom. **PDF mit Markierungen** downloads a copy containing all matched
evidence; **Original-PDF** opens the unchanged source.
Download the result as JSON to retain the exact claim, evidence and model metrics.
Editing the claim hides its old assessment; it remains available in history.

Install `uv pip install sentence-transformers rank-bm25` in the project environment
to enable **Zusätzlichen Beleg suchen** for new claim checks. This option is
selected by default when the dependencies are available. The first use can
download the pinned local embedding model. The server searches the booklet and
asks Apertus to select one additional citation after the verdict. Clear the
checkbox to run a scoped-only check. A failed search still returns the original
verdict and citations.

Browser claim checks with additional evidence search have a 180-second deadline
and up to 120 seconds per Apertus request. Scoped-only and retrieval-first checks
have a 90-second deadline and up to 60 seconds per request. SDK retries are off.
The result panel shows the current stage and offers a retry if Apertus times out.
If the deadline is reached during the additional search, the completed scoped
result is returned.

**Belegsuche zuerst** is an alternative under **Prüfmethode**. It searches the
booklet locally and asks Apertus for a verdict and citations from up to 20
retrieved excerpts. **Gesamtes Büchlein prüfen** remains the default.

**Create a podcast.** Choose **Podcast erstellen** and the proposal. Anna and Ryan
explain it in German. The pipeline records the conversation, measures its duration,
and extends it until the audio reaches at least eight minutes. The interface shows
actual stages: writing, recording and advisory factual review. Audio is available
before the review finishes. Play or download the WAV, open the transcript and
inspect the factual review. A completed review does not mean every claim is correct.

**Check podcast coverage.** After factual review finishes, select **Themen prüfen**. The model selects up to ten topics from the booklet for this proposal, then matches each against supported transcript claims. Expand a topic to read its source quotation and any matching dialogue. The percentage counts topics with a verified match. A missing match can also mean that the factual review did not capture that point. The check uses the configured model and saves the result with the recording for later visits.

**Return to a job.** Open **Bisherige Aufträge** and select an entry. Its URL includes
the job ID, so reloading restores that selection. One claim check and one podcast
may run at a time; a running job can always be reopened. Losing the browser
connection does not stop work while Python is running. The UI reconnects automatically.

## Saved outputs and recovery

All results stay in `runs/ui/<job-id>/`, ignored by Git:

| File | Contents |
| --- | --- |
| `check.json` | Claim, proposal, status, timestamp and result, including evidence and metrics |
| `evidence-highlights.json` | Cached page-relative rectangles for each quotation |
| `evidence.pdf` | Source copy with native PDF highlight annotations |
| `podcast.wav` | Complete recording, available before advisory review |
| `final-script.md` | The recorded transcript |
| `review.html` | Advisory review with claim highlights and source quotations |
| `pipeline.json`, `draft.json`, `.speech-cache/` | Existing pipeline checkpoints used for resume |

Claim results and podcast checkpoints survive server restarts. An interrupted claim
can be reopened and submitted again. Interrupted podcasts offer
**Gespeicherten Auftrag fortsetzen**; unfinished reviews offer **Faktenprüfung
fortsetzen**. Resume reuses finished work and requires the same source and model/speech
settings. Earlier jobs remain accessible through history. Corrupt history files are
skipped at startup with a server warning, without deleting them.

Evidence markings are generated locally when a completed check is opened, including
older saved checks. No model request is needed. Matching uses the quoted text and
page, tolerating PDF layout whitespace. Short excerpts mark their own words;
full-page quotations mark the quoted page text. Unmatched text stays unmarked.

The downloadable claim JSON retains the source's extracted text. The interface
collapses its PDF layout whitespace for readability; the words are unchanged.
Automated assessments can be wrong and evidence selection can be incomplete.
Review original pages before relying on a result.

## Develop

Keep the Python server running and start Vite in another terminal:

```sh
npm --prefix nli-ui run dev -- --host 127.0.0.1 --port 4173
```

Open http://127.0.0.1:4173 for hot reload. Vite proxies `/api` to Python on port 8765.
Frontend changes update immediately; Python changes require restarting the backend.
The interface uses shadcn/ui New York components, Radix, Tailwind CSS 4 and Lucide.
Theme tokens and the responsive workspace layout live in `src/styles.css`.
Generated UI primitives live in `src/components/ui/`; workflow views compose them.

Add components from the frontend directory using the existing configuration:

```sh
cd nli-ui
npx shadcn@latest add component-name
```

The setup follows the [shadcn Vite guide](https://ui.shadcn.com/docs/installation/vite).
The application remains JavaScript; `jsconfig.json` and Vite share the `@/` alias.

| Location | Responsibility |
| --- | --- |
| `src/App.jsx` | Current workflow, form values, selected job and source page |
| `src/useJobs.js` | Polling, connection recovery, submission and request cleanup |
| `src/api.js` | HTTP requests and shared job labels/formatting |
| `src/components/` | Request form, claim and podcast results, history, source viewer |
| `src/components/ui/` | Generated shadcn primitives used by the workflow views |
| `src/styles.css` | Tailwind entry, theme tokens, fonts and responsive workspace layout |
| `components.json` | shadcn CLI configuration for future component additions |
| `../src/voting_nli/web.py` | Local HTTP adapter, job persistence and artifact downloads |
| `../src/voting_nli/pdf_evidence.py` | Exact quotation matching, preview geometry and PDF annotations |

The server delegates to `check_booklet` and `create_podcast`; it does not duplicate
inference or podcast generation. Claim JSON uses the pipeline's atomic JSON writer.
Model and speech errors are sanitized before they reach the browser.

Run from the repository root:

```sh
make test
npm --prefix nli-ui run build
npm --prefix nli-ui test
```

Build before frontend tests: the Sites packaging test checks the generated outputs.
Python HTTP tests use mocked inference/speech to exercise validation, concurrency,
restart recovery, configuration readiness, downloads and resume without API costs.
Node tests cover transport errors, cancellation, job labels, duration and Sites packaging.
PDF checks cover exact and wrapped quotes, overlapping evidence, page rotation,
all bundled passages and source preservation. HTTP checks cover cached markings
and annotated PDF downloads, including HEAD and byte ranges.
Component rendering checks cover evidence escaping, marker geometry, download links, partial reviews,
failure recovery and form semantics without starting a development server.

## Submission limits

The server is bound to loopback and intended for one local user. It accepts the two
included proposals, with no arbitrary filesystem paths or PDF uploads. There is no
live web research. Existing Sites packaging is preserved, but static hosting does
not supply the Python API; public deployment needs a separately hosted backend and
access control. The UI never substitutes simulated results for a failed request.

Assets: Source Sans 3 (SIL Open Font License), Lucide icons (ISC), shadcn/ui (MIT), and the original
booklet from the Federal Chancellery. Unofficial student project, unaffiliated with ch.ch.
