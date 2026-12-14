"""Render verified transcripts and review older recordings."""

from concurrent.futures import ThreadPoolExecutor
from functools import partial
import hashlib
from html import escape
import json
from pathlib import Path

from voting_nli.cases import Booklet
from voting_nli.dialogue import prompts
from voting_nli.dialogue.podcast import SECTION_TITLES
from voting_nli.dialogue.transcript import PODCAST_VERIFICATION_METHOD
from voting_nli.dialogue.workflow import _request_validated, _validate_extraction, _verify_round, write_json
from voting_nli.model import Model
from voting_nli.nli import Classifier


LABELS = {0: "Supported", 1: "Unsupported", 2: "Contradicted", None: "Unchecked"}
EXTRACTION_WORKERS = 4
CLAIM_WORKERS = 8


REVIEW_LABELS = {
    "de": {0: "Gestützt", 1: "Nicht ausreichend belegt", 2: "Widersprochen", None: "Nicht geprüft"},
    "fr": {0: "Confirmé", 1: "Non étayé", 2: "Contredit", None: "Non vérifié"},
    "it": {0: "Confermato", 1: "Non corroborato", 2: "Contraddetto", None: "Non verificato"},
    "en": LABELS,
}

# Title, recording link, transcript link, notice, incomplete-check label, page label, no citation.
REVIEW_TEXT = {
    "de": ("Podcast-Prüfbericht", "Podcast anhören", "Originaltranskript",
           "Die automatische Prüfung kann Fehler enthalten. Aufnahme und Transkript wurden unverändert übernommen.",
           "Unvollständige Prüfung", "Seite", "Kein Quellenzitat verfügbar."),
    "fr": ("Rapport de vérification du podcast", "Écouter le podcast", "Transcription originale",
           "La vérification automatique peut comporter des erreurs. L’enregistrement et la transcription sont reproduits tels quels.",
           "Vérification incomplète", "Page", "Aucun extrait de la source disponible."),
    "it": ("Rapporto di verifica del podcast", "Ascolta il podcast", "Trascrizione originale",
           "La verifica automatica può contenere errori. La registrazione e la trascrizione sono riportate come in origine.",
           "Verifica incompleta", "Pagina", "Nessuna citazione della fonte disponibile."),
    "en": ("Podcast fact-check", "Listen to the podcast", "Original transcript",
           "The automated review may contain errors. The recording and transcript are reproduced as recorded.",
           "Check incomplete", "Page", "No source quotation available."),
}

REVIEW_STATUS = {
    "de": {"complete": "Abgeschlossen", "partial": "Unvollständig"},
    "fr": {"complete": "Terminé", "partial": "Incomplet"},
    "it": {"complete": "Completata", "partial": "Incompleta"},
    "en": {"complete": "Complete", "partial": "Incomplete"},
}


def _highlight(text: str, claims: list[dict], labels: dict = LABELS) -> str:
    ranges = []
    for claim in claims:
        if claim.get("label") == 0:
            continue
        start = text.find(claim["text"])
        if start >= 0:
            ranges.append((start, start + len(claim["text"]), claim.get("label")))
    boundaries = sorted({0, len(text)} | {point for start, end, _ in ranges for point in (start, end)})
    fragments = []
    for start, end in zip(boundaries, boundaries[1:]):
        overlapping = [label for a, b, label in ranges if a <= start < b]
        fragment = escape(text[start:end])
        if overlapping:
            label = max(overlapping, key=lambda value: {None: 0, 1: 1, 2: 2}[value])
            name = LABELS[label]
            fragment = f'<mark class="{name.lower()}" title="{escape(labels[label])}">{fragment}</mark>'
        fragments.append(fragment)
    return "".join(fragments)


def _write_review(path: Path, script: dict, review: dict) -> None:
    language = script.get("language", "de")
    labels = REVIEW_LABELS[language]
    title, listen, transcript, notice, incomplete, page_label, no_citation = REVIEW_TEXT[language]
    status = REVIEW_STATUS[language][review["status"]]
    current = review["rounds"][0]
    claims = current["claims"]
    non_factual = {entry["turn_id"] for entry in current["non_factual_turns"]}
    parts = [
        f'<!doctype html><html lang="{language}"><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        f'<title>{title}</title>',
        '<style>body{font:18px/1.65 system-ui;max-width:900px;margin:40px auto;padding:0 24px;color:#20242a}'
        'mark{color:inherit;padding:1px 0}.contradicted{background:#ffd0cd}.unsupported{background:#ffe6a6}'
        '.unchecked{background:#e4e7eb}article{margin:28px 0}blockquote{border-left:3px solid #aaa;padding-left:16px}'
        'li{margin:12px 0}small{color:#50565e}</style>',
        f'<h1>{escape(script["vote"])}</h1>',
        f'<p><a href="podcast.wav">{listen}</a> · <a href="final-script.md">{transcript}</a></p>',
        f'<p>{title} · <strong>{status}</strong>. {notice}</p>',
        f'<p><mark class="contradicted">{labels[2]}</mark> · '
        f'<mark class="unsupported">{labels[1]}</mark> · <mark class="unchecked">{labels[None]}</mark></p>',
    ]
    for error in review["errors"]:
        parts.append(f'<p>{incomplete}: {escape(error["section"])} ({escape(error["error_type"])}).</p>')
    by_id = {turn["id"]: turn for turn in script["turns"]}
    titles = SECTION_TITLES.get(language) if review.get("verified_before_audio") else None
    for index, section in enumerate(script["sections"]):
        heading = titles[index] if titles else section["title"]
        parts.append(f'<h2>{escape(heading)}</h2>')
        for turn_id in section["turn_ids"]:
            turn = by_id[turn_id]
            selected = [claim for claim in claims if claim["turn_id"] == turn_id]
            text = _highlight(turn["text"], selected, labels)
            if not selected and turn_id not in non_factual:
                text = f'<mark class="unchecked" title="{labels[None]}">{escape(turn["text"])}</mark>'
            parts.append(f'<article><small>{escape(turn_id)} · {escape(turn["speaker"])}</small><p>{text}</p>')
            if selected:
                parts.append('<ul>')
                for claim in selected:
                    expanded = "" if claim.get("label") == 0 else " open"
                    parts.append(f'<li><details{expanded}><summary><strong>{labels[claim.get("label")]}</strong> · '
                                 f'{escape(claim["text"])}</summary>')
                    for evidence in claim.get("evidence", []):
                        parts.append(f'<blockquote>{page_label} {evidence["page"]}: {escape(evidence["text"])}</blockquote>')
                    if not claim.get("evidence"):
                        parts.append(f'<p><small>{no_citation}</small></p>')
                    parts.append('</details></li>')
                parts.append('</ul>')
            parts.append('</article>')
    parts.append('</html>')
    temporary = path.with_suffix(".tmp")
    temporary.write_text("\n".join(parts) + "\n", encoding="utf-8")
    temporary.replace(path)


def review_podcast(script: dict, script_path: Path, booklet: Booklet, model: Model, output_dir: Path) -> str:
    path = output_dir / "review.json"
    digest = hashlib.sha256(script_path.read_bytes()).hexdigest()
    if path.exists():
        review = json.loads(path.read_text(encoding="utf-8"))
        if review.get("script_sha256") != digest:
            raise ValueError("Saved review does not match the recorded transcript.")
    else:
        review = {
            "script_sha256": digest, "source": script["source"], "vote": script["vote"],
            "verification_method": PODCAST_VERIFICATION_METHOD,
            "model_calls": [], "extracted_sections": [],
            "rounds": [{"round": 0, "turns": script["turns"], "claims": [], "non_factual_turns": []}],
        }
    review.update(status="running", errors=[])
    write_json(path, review)
    by_id = {turn["id"]: turn for turn in script["turns"]}
    current = review["rounds"][0]
    with ThreadPoolExecutor(max_workers=EXTRACTION_WORKERS) as pool:
        pending = []
        for index, section in enumerate(script["sections"]):
            if index in review["extracted_sections"]:
                continue
            turns = [by_id[turn_id] for turn_id in section["turn_ids"]]
            section_log = {"model_calls": []}
            future = pool.submit(
                _request_validated, model, prompts.extraction(script["vote"], turns), section_log,
                f"post-recording extraction {index + 1}", partial(_validate_extraction, turns=turns),
            )
            pending.append((index, section["title"], section_log, future))
        # Only this thread assigns claim IDs and writes checkpoints.
        for index, title, section_log, future in pending:
            try:
                claims, non_factual = future.result()
            except Exception as error:
                review["errors"].append({"section": title, "error_type": type(error).__name__})
            else:
                for claim in claims:
                    claim.update(id=f"c{len(current['claims']) + 1:03d}", passage_ids=[])
                    current["claims"].append(claim)
                current["non_factual_turns"].extend(non_factual)
                review["extracted_sections"].append(index)
            review["model_calls"].extend(section_log["model_calls"])
            write_json(path, review)
    try:
        _verify_round(review, path, Classifier(model), {passage.id: passage for passage in booklet.passages},
                      max_workers=CLAIM_WORKERS)
    except Exception as error:
        review["errors"].append({"section": "Claim checks", "error_type": type(error).__name__})
    review["status"] = "partial" if review["errors"] else "complete"
    write_json(path, review)
    _write_review(output_dir / "review.html", script, review)
    return review["status"]


def write_verified_review(verification: Path, digest: str) -> None:
    """Reuse the final NLI results without asking a second model to review the recording."""
    data = verification.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("The verification log changed during recording.")
    log = json.loads(data)
    review = {key: log[key] for key in ("source", "vote", "verification_method", "rounds")}
    review.update(script_sha256=digest, status="complete", errors=[], verified_before_audio=True)
    script = {**log, "turns": log["rounds"][-1]["turns"]}
    _write_review(verification.with_name("review.html"), script, review)
    write_json(verification.with_name("review.json"), review)
