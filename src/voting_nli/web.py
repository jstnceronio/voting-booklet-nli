"""Local browser interface; inference and checkpoint recovery stay in Python."""

from datetime import datetime, timezone
from functools import cached_property, partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from importlib.util import find_spec
import json
import logging
from pathlib import Path
import re
import threading
from time import perf_counter
from urllib.parse import parse_qs, urlsplit
from uuid import uuid4

from pydantic import ValidationError

from voting_nli.config import Settings, SpeechSettings
from voting_nli.dialogue.coverage import check_coverage, proposal_pages
from voting_nli.dialogue.pipeline import create_podcast
from voting_nli.dialogue.workflow import write_json
from voting_nli.model import Model, ModelTimeoutError, claim_deadline, claim_timeout_limits
from voting_nli.nli.cli import check_booklet
from voting_nli.nli.evidence_rag import LocalEvidenceRetriever
from voting_nli.pdf_evidence import highlight_evidence


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BALLOT = "2026-06-14"
ballot_index = Path(__file__).with_name("federal_ballots.json")
if not ballot_index.is_file():
    ballot_index = ROOT / "data/booklets/federal_ballots.json"
BALLOTS = json.loads(ballot_index.read_text(encoding="utf-8"))
PDF = ROOT / "data/booklets/2026_06_14_de.pdf"
PROPOSALS = tuple(BALLOTS[DEFAULT_BALLOT]["de"]["proposals"])


def booklet_pdf(language: str, ballot_date: str = DEFAULT_BALLOT) -> Path:
    if ballot_date == DEFAULT_BALLOT and language == "de":
        return PDF
    return PDF.with_name(f"{ballot_date.replace('-', '_')}_{language}.pdf")


ARTIFACTS = {"podcast.wav": "audio/wav", "review.html": "text/html; charset=utf-8",
             "final-script.md": "text/plain; charset=utf-8", "check.json": "application/json; charset=utf-8",
             "evidence.pdf": "application/pdf"}
ACTIVE = {"queued", "running"}
JOB_PATH = re.compile(r"/api/jobs/([0-9a-f]{32})(?:/([^/]+))?")
CLAIM_TIMEOUT_MESSAGE = "Apertus hat zu lange gebraucht. Starten Sie die Prüfung erneut."


def configuration(language: str = "de", ballot_date: str = DEFAULT_BALLOT) -> dict:
    """Report readiness without returning credentials or validation inputs."""
    issues = []
    try:
        settings = Settings()
        if not all((settings.api_key.strip(), settings.base_url.strip(), settings.model.strip())):
            issues.append("API_KEY, BASE_URL und MODEL in .env prüfen.")
    except ValidationError:
        issues.append("API_KEY, BASE_URL und MODEL in .env ergänzen.")
    if not booklet_pdf(language, ballot_date).is_file():
        issues.append("Das Abstimmungsbüchlein fehlt im Ordner data/booklets/.")
    check_ready = not issues
    try:
        SpeechSettings()
    except ValidationError:
        issues.append("Für Podcasts zusätzlich LLMHUB_API_KEY in .env ergänzen.")
    return {
        "check_ready": check_ready, "podcast_ready": not issues, "issues": issues,
        "evidence_rag_available": all(find_spec(name) is not None for name in (
            "numpy", "rank_bm25", "sentence_transformers",
        )),
    }


class Jobs:
    def __init__(self, directory: Path):
        self.directory = directory
        self.lock = threading.Lock()
        self.jobs = {}
        # Reuse the pipeline's checkpoints rather than persisting a second job database.
        checkpoints = [*directory.glob("*/pipeline.json"), *directory.glob("*/check.json")]
        for checkpoint in sorted(checkpoints, key=lambda p: p.stat().st_mtime):
            if not re.fullmatch(r"[0-9a-f]{32}", checkpoint.parent.name):
                continue
            try:
                state = json.loads(checkpoint.read_text(encoding="utf-8"))
                language = state.get("language", "de")
                ballot_date = state.get("ballot_date", DEFAULT_BALLOT)
                if checkpoint.name == "pipeline.json":
                    # Podcast checkpoints already pin the source PDF path for resumption.
                    source = Path(state.get("source", {}).get("path", "")).stem
                    source_date = source[:10].replace("_", "-")
                    ballot_date = source_date if source_date in BALLOTS else DEFAULT_BALLOT
                if (
                    not isinstance(language, str) or not isinstance(ballot_date, str)
                    or state.get("vote") not in BALLOTS.get(ballot_date, {}).get(language, {}).get("proposals", {})
                ):
                    raise ValueError("Unknown proposal or ballot date")
                if checkpoint.name == "check.json":
                    if state.get("id") != checkpoint.parent.name or state.get("kind") != "check":
                        raise ValueError("Invalid saved check")
                    if state["status"] in ACTIVE:
                        state.update(status="interrupted", error="Die Prüfung wurde unterbrochen. Starten Sie sie erneut.")
                    self.jobs[state["id"]] = state
                    continue
            except (OSError, ValueError, KeyError, AttributeError):
                logging.warning("Skipping unreadable UI checkpoint: %s", checkpoint)
                continue
            complete = state.get("stage") == "complete"
            self.jobs[checkpoint.parent.name] = {
                "id": checkpoint.parent.name, "kind": "podcast", "vote": state["vote"],
                "language": language, "ballot_date": ballot_date,
                "status": "complete" if complete else "failed" if state.get("status") == "failed" else "interrupted",
                "created_at": datetime.fromtimestamp(checkpoint.parent.stat().st_mtime, timezone.utc).isoformat(),
            }

    @cached_property
    def evidence_retriever(self) -> LocalEvidenceRetriever:
        return LocalEvidenceRetriever()

    def snapshot(self, job_id: str) -> dict:
        with self.lock:
            job = self.jobs[job_id].copy()
        stage = job.get("stage", job["status"]) if job["status"] in ACTIVE else job["status"]
        job.update(language=job.get("language", "de"), ballot_date=job.get("ballot_date", DEFAULT_BALLOT),
                   stage=stage, artifacts={}, can_resume=False)
        if job["kind"] == "check" and (self.directory / job_id / "check.json").is_file():
            job["artifacts"]["check.json"] = f"/api/jobs/{job_id}/check.json"
            if (self.directory / job_id / "evidence.pdf").is_file():
                job["artifacts"]["evidence.pdf"] = f"/api/jobs/{job_id}/evidence.pdf"
        if job["kind"] == "podcast":
            directory = self.directory / job_id
            checkpoint = directory / "pipeline.json"
            if checkpoint.exists():
                state = json.loads(checkpoint.read_text(encoding="utf-8"))
                job.update(strict=state.get("pipeline_version") == 4, stage=state.get("stage", job["status"]),
                           duration_seconds=state.get("audio", {}).get("duration_seconds"),
                           review_status=state.get("result", {}).get("review_status", "pending"))
                if job["status"] == "failed":
                    job.setdefault("error", "Der Auftrag ist fehlgeschlagen. Setzen Sie den gespeicherten Auftrag fort.")
                    calls = state.get("model_calls", [])
                    if job["stage"] == "verification" and state.get("error_type") == "ValueError":
                        job["error"] = ("Die Prüfung des Podcasts konnte nicht abgeschlossen werden. "
                                        "Setzen Sie den gespeicherten Auftrag fort.")
                    elif state.get("error_type") == "ValueError" and calls and calls[-1].get("validation_error"):
                        job["error"] = ("Die KI-Antwort hatte ein ungültiges Dialogformat. "
                                        "Die fertigen Abschnitte sind gespeichert. Setzen Sie den Auftrag fort.")
                job["can_resume"] = job["status"] not in ACTIVE and (
                    job["status"] != "complete" or job["review_status"] != "complete"
                )
                if state.get("needs_review"):
                    job.update(can_resume=False, error="Nicht alle Aussagen konnten belegt werden. Es wurde kein Audio erstellt.")
                elif state.get("error_type") == "AudioDurationError":
                    job.update(can_resume=False, error="Die Aufnahme liegt ausserhalb von 8–12 Minuten. Starten Sie einen neuen Podcast.")
                elif "pipeline_version" in state and not job["strict"]:
                    job["can_resume"] = False
            coverage = directory / "coverage.json"
            if coverage.is_file():
                job["coverage"] = json.loads(coverage.read_text(encoding="utf-8"))
            job["artifacts"] = {
                name: f"/api/jobs/{job_id}/{name}"
                for name in ARTIFACTS if (directory / name).is_file()
            }
        return job

    def all(self) -> list[dict]:
        with self.lock:
            ids = list(self.jobs)
        return [self.snapshot(job_id) for job_id in ids]

    def highlights(self, job_id: str) -> dict:
        """Build display artifacts lazily, including for checks saved before this feature."""
        with self.lock:
            job = self.jobs[job_id]
            if job["kind"] != "check" or job["status"] != "complete":
                raise ValueError("Highlights require a completed claim check.")
            directory = self.directory / job_id
            metadata = directory / "evidence-highlights.json"
            output = directory / "evidence.pdf"
            if metadata.is_file():
                saved = json.loads(metadata.read_text(encoding="utf-8"))
                if not saved.get("pdf_url") or output.is_file():
                    return saved
            pdf = booklet_pdf(job.get("language", "de"), job.get("ballot_date", DEFAULT_BALLOT))
            data, annotated = highlight_evidence(pdf, job["result"]["evidence"])
            data["pdf_url"] = None
            if annotated:
                temporary = output.with_suffix(".tmp")
                temporary.write_bytes(annotated)
                temporary.replace(output)
                data["pdf_url"] = f"/api/jobs/{job_id}/evidence.pdf"
            write_json(metadata, data)
            return data

    def start(
        self, kind: str, vote: str, claim: str = "", *, resume_id: str | None = None,
        language: str = "de", ballot_date: str = DEFAULT_BALLOT, evidence_rag: bool = False,
        booklet_mode: str = "scoped",
    ) -> dict:
        Settings()
        if kind == "podcast":
            SpeechSettings()
        with self.lock:
            if any(job["kind"] == kind and job["status"] in ACTIVE for job in self.jobs.values()):
                raise RuntimeError("Ein Auftrag dieser Art läuft bereits. Bitte warten Sie.")
            job_id = resume_id or uuid4().hex
            job = {"id": job_id, "kind": kind, "vote": vote, "claim": claim.strip() if kind == "check" else "",
                   "language": language, "ballot_date": ballot_date, "status": "queued", "created_at": datetime.now(timezone.utc).isoformat()}
            if kind == "check":
                job["evidence_rag"] = evidence_rag
                job["booklet_mode"] = booklet_mode
                (self.directory / job_id).mkdir(parents=True)
                write_json(self.directory / job_id / "check.json", job)
            self.jobs[job_id] = job
        threading.Thread(target=self._run, args=(job_id, bool(resume_id)), daemon=True).start()
        return self.snapshot(job_id)

    def _finish_check(self, job_id: str, **updates) -> None:
        """Publish one final state even when the worker and deadline race."""
        with self.lock:
            job = self.jobs[job_id]
            if job["status"] != "running":
                return
            completed = {**job, **updates}
            try:
                write_json(self.directory / job_id / "check.json", completed)
            except OSError:
                logging.warning("Could not save UI check %s", job_id)
                completed.update(status="failed", error="Prüfung konnte nicht gespeichert werden.")
                completed.pop("result", None)
            job.update(completed)

    def _run_check(self, job: dict) -> None:
        job_id = job["id"]
        scoped_result = None

        def set_stage(stage: str) -> None:
            with self.lock:
                if job["status"] == "running":
                    job["stage"] = stage

        def save_scoped_result(result: dict) -> None:
            nonlocal scoped_result
            scoped_result = {**result, "evidence_rag": "selection_error"}
            scoped_result.pop("id", None)
            set_stage("local evidence retrieval")

        def timed_out(stage: str, cause: str) -> None:
            logging.warning("UI check %s timed out at %s (%s).", job_id, stage, cause)
            diagnostics = {"timeout_stage": stage, "timeout_cause": cause}
            if scoped_result is not None:
                self._finish_check(job_id, status="complete", result=scoped_result, **diagnostics)
            else:
                self._finish_check(job_id, status="failed", error=CLAIM_TIMEOUT_MESSAGE, **diagnostics)

        set_stage("reading booklet")
        budget, request_timeout = claim_timeout_limits(evidence_rag=job["evidence_rag"])
        # Leave time to publish a result when an optional model call hits its budget.
        deadline = claim_deadline(perf_counter(), budget)
        timer = threading.Timer(budget, lambda: timed_out(job["stage"], "deadline"))
        timer.daemon = True
        timer.start()
        try:
            model = Model(
                timeout_seconds=request_timeout, max_retries=0,
                deadline=deadline, on_stage=set_stage,
            )
            pdf = booklet_pdf(job["language"], job["ballot_date"])
            options = {"vote": job["vote"], "model": model}
            if job["booklet_mode"] == "retrieval-first":
                set_stage("local evidence retrieval")
                options.update(retrieval_first=True, retriever_factory=lambda: self.evidence_retriever)
            elif job["evidence_rag"]:
                options.update(
                    evidence_rag=True, retriever_factory=lambda: self.evidence_retriever,
                    on_scoped_result=save_scoped_result,
                )
            result = check_booklet(pdf, job["claim"], **options)
            self._finish_check(job_id, status="complete", result=result)
        except ModelTimeoutError as error:
            timed_out(error.stage, error.cause)
        except Exception as error:
            self._finish_check(
                job_id, status="failed",
                error=f"Auftrag fehlgeschlagen ({type(error).__name__}). "
                      "Prüfen Sie die Serverkonfiguration und versuchen Sie es erneut.",
            )
        finally:
            timer.cancel()

    def _run(self, job_id: str, resume: bool) -> None:
        with self.lock:
            job = self.jobs[job_id]
            job["status"] = "running"
        if job["kind"] == "check":
            self._run_check(job)
            return
        try:
            language = job["language"]
            pdf = booklet_pdf(language, job["ballot_date"])
            create_podcast(pdf, job["vote"], self.directory / job_id, resume=resume, language=language)
            with self.lock:
                job.update(status="complete", result=None)
        except Exception as error:
            # Upstream exceptions may contain credentials or request data; expose only the type.
            with self.lock:
                job.update(status="failed", error=f"Auftrag fehlgeschlagen ({type(error).__name__}). "
                           "Prüfen Sie die Serverkonfiguration und versuchen Sie es erneut.")


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, jobs: Jobs, **kwargs):
        self.jobs = jobs
        super().__init__(*args, directory=str(ROOT / "nli-ui/dist/client"), **kwargs)

    def _json(self, status: int, value: dict) -> None:
        data = json.dumps(value, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(data)

    def _artifact(self, path: Path) -> None:
        size = path.stat().st_size
        start, end = 0, size - 1
        requested = self.headers.get("Range")
        if requested:
            match = re.fullmatch(r"bytes=(\d*)-(\d*)", requested)
            if match and any(match.groups()):
                first, last = match.groups()
                start = int(first) if first else max(0, size - int(last))
                end = min(int(last), size - 1) if first and last else size - 1
            if not match or not any(match.groups()) or not 0 <= start <= end < size:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
        self.send_response(206 if requested else 200)
        self.send_header("Content-Type", ARTIFACTS[path.name])
        self.send_header("Content-Length", str(end - start + 1))
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        if requested:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        if self.command == "HEAD":
            return
        with path.open("rb") as source:
            source.seek(start)
            remaining = end - start + 1
            while remaining:
                chunk = source.read(min(64 * 1024, remaining))
                if not chunk:
                    break
                self.wfile.write(chunk)
                remaining -= len(chunk)

    def _local_request(self) -> bool:
        host = urlsplit(f"http://{self.headers.get('Host', '')}").hostname
        origin = self.headers.get("Origin")
        return host in {"localhost", "127.0.0.1"} and (
            not origin or origin in {"http://127.0.0.1:4173", "http://localhost:4173",
                                    "http://127.0.0.1:8765", "http://localhost:8765"}
        )

    def do_GET(self) -> None:
        if not self._local_request():
            self._json(403, {"error": "Nur lokaler Zugriff ist erlaubt."})
            return
        url = urlsplit(self.path)
        path = url.path
        if path == "/api/jobs":
            query = parse_qs(url.query)
            language = query.get("language", ["de"])[0]
            ballot_date = query.get("ballot_date", [DEFAULT_BALLOT])[0]
            if language not in BALLOTS.get(ballot_date, {}):
                self._json(400, {"error": "Ungültiges Abstimmungsdatum oder ungültige Sprache."})
                return
            self._json(200, {"jobs": self.jobs.all(), "configuration": configuration(language, ballot_date)})
            return
        match = JOB_PATH.fullmatch(path)
        if match:
            job_id, artifact = match.groups()
            try:
                job = self.jobs.snapshot(job_id)
            except KeyError:
                self._json(404, {"error": "Auftrag nicht gefunden."})
                return
            if artifact is None:
                self._json(200, job)
            elif artifact in {"highlights", "evidence.pdf"}:
                if job["kind"] != "check" or job["status"] != "complete":
                    self._json(409, {"error": "Markierungen sind nur für abgeschlossene Prüfungen verfügbar."})
                    return
                try:
                    data = self.jobs.highlights(job_id)
                    if artifact == "highlights":
                        self._json(200, data)
                    elif data["pdf_url"]:
                        self._artifact(self.jobs.directory / job_id / "evidence.pdf")
                    else:
                        self._json(404, {"error": "Keine markierbaren Belegstellen gefunden."})
                except (OSError, RuntimeError, ValueError):
                    self._json(503, {"error": "Belegstellen konnten nicht markiert werden. Versuchen Sie es erneut."})
            elif artifact in job["artifacts"]:
                # Only public outputs of this run are downloadable; never logs or arbitrary paths.
                self._artifact(self.jobs.directory / job_id / artifact)
            else:
                self._json(404, {"error": "Datei noch nicht verfügbar."})
            return
        if path.startswith("/api/"):
            self._json(404, {"error": "API-Endpunkt nicht gefunden."})
            return
        if self.command == "HEAD":
            super().do_HEAD()
        else:
            super().do_GET()

    def do_HEAD(self) -> None:
        self.do_GET()

    def do_POST(self) -> None:
        if not self._local_request():
            self._json(403, {"error": "Nur lokaler Zugriff ist erlaubt."})
            return
        if self.headers.get_content_type() != "application/json":
            self._json(415, {"error": "JSON erforderlich."})
            return
        path = urlsplit(self.path).path
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 8192:
                raise ValueError("Anfrage fehlt oder ist zu gross.")
            body = json.loads(self.rfile.read(length))
            if not isinstance(body, dict):
                raise ValueError("JSON-Objekt erforderlich.")
            match = JOB_PATH.fullmatch(path)
            if match and match[2] == "coverage":
                saved = self.jobs.snapshot(match[1])
                if saved["kind"] != "podcast" or saved["status"] != "complete" or saved["review_status"] != "complete":
                    self._json(409, {"error": "Die Themenprüfung benötigt eine abgeschlossene Faktenprüfung."})
                    return
                try:
                    date, language = saved["ballot_date"], saved["language"]
                    summary = BALLOTS[date][language]["proposals"][saved["vote"]]
                    report = check_coverage(self.jobs.directory / saved["id"], booklet_pdf(language, date),
                                            proposal_pages(date, language, summary))
                except Exception as error:
                    logging.warning("Podcast coverage failed (%s)", type(error).__name__)
                    self._json(503, {"error": "Themenprüfung fehlgeschlagen. Bitte erneut versuchen."})
                    return
                self._json(200, report)
                return
            if match and match[2] == "resume":
                saved = self.jobs.snapshot(match[1])
                if not saved["can_resume"]:
                    self._json(409, {"error": "Dieser Auftrag kann nicht fortgesetzt werden."})
                    return
                job = self.jobs.start(
                    "podcast", saved["vote"], resume_id=saved["id"],
                    language=saved["language"], ballot_date=saved["ballot_date"],
                )
            elif path in {"/api/check", "/api/podcasts"}:
                vote = body.get("vote")
                language = body.get("language", "de")
                ballot_date = body.get("ballot_date", DEFAULT_BALLOT)
                if (
                    not isinstance(ballot_date, str) or not isinstance(language, str) or not isinstance(vote, str)
                    or vote not in BALLOTS.get(ballot_date, {}).get(language, {}).get("proposals", {})
                ):
                    raise ValueError("Bitte wählen Sie eine gültige Vorlage.")
                claim = body.get("claim", "")
                evidence_rag = body.get("evidence_rag", False) if path == "/api/check" else False
                booklet_mode = body.get("booklet_mode", "scoped") if path == "/api/check" else "scoped"
                if not isinstance(evidence_rag, bool):
                    raise ValueError("Die Belegsuche muss ein boolescher Wert sein.")
                if booklet_mode not in ("scoped", "retrieval-first") or (booklet_mode == "retrieval-first" and evidence_rag):
                    raise ValueError("Ungültiger Prüfmodus.")
                if path == "/api/check" and (not isinstance(claim, str) or not 1 <= len(claim.strip()) <= 1200):
                    raise ValueError("Bitte geben Sie eine Behauptung mit 1–1200 Zeichen ein.")
                job = self.jobs.start(
                    "check" if path == "/api/check" else "podcast", vote, claim,
                    language=language, ballot_date=ballot_date, evidence_rag=evidence_rag, booklet_mode=booklet_mode,
                )
            else:
                self._json(404, {"error": "API-Endpunkt nicht gefunden."})
                return
            self._json(202, job)
        except ValidationError:
            self._json(503, {"error": "Serverkonfiguration fehlt oder ist ungültig. "
                        "Setzen Sie API_KEY, BASE_URL und MODEL in .env; für Podcasts zusätzlich LLMHUB_API_KEY."})
        except (ValueError, UnicodeError):
            message = ("Ungültige Anfrage. Vorlage wählen und eine Behauptung mit 1–1200 Zeichen eingeben."
                       if path == "/api/check" else "Ungültige Anfrage. Wählen Sie eine gültige Sprache und Vorlage.")
            self._json(400, {"error": message})
        except KeyError:
            self._json(404, {"error": "Auftrag nicht gefunden."})
        except RuntimeError as error:
            self._json(409, {"error": str(error)})
        except OSError:
            self._json(500, {"error": "Auftrag konnte nicht gespeichert werden. Prüfen Sie die Schreibrechte im Ordner runs/ui/."})


def main() -> None:
    # shortcut: one local user and the included voting materials.
    jobs = Jobs(ROOT / "runs/ui")
    server = ThreadingHTTPServer(("127.0.0.1", 8765), partial(Handler, jobs=jobs))
    print("Voting UI: http://127.0.0.1:8765 (Ctrl+C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
