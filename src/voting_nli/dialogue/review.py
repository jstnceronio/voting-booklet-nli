"""Review the recorded transcript without changing it or blocking its audio."""

import hashlib
from html import escape
import json
from pathlib import Path

from voting_nli.cases import Booklet
from voting_nli.dialogue import prompts
from voting_nli.dialogue.transcript import PODCAST_VERIFICATION_METHOD
from voting_nli.dialogue.workflow import _request_validated, _validate_extraction, _verify_round, write_json
from voting_nli.model import Model
from voting_nli.nli import Classifier


LABELS = {0: "Supported", 1: "Unsupported", 2: "Contradicted", None: "Unchecked"}


def _highlight(text: str, claims: list[dict]) -> str:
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
        labels = [label for a, b, label in ranges if a <= start < b]
        fragment = escape(text[start:end])
        if labels:
            label = max(labels, key=lambda value: {None: 0, 1: 1, 2: 2}[value])
            name = LABELS[label]
            fragment = f'<mark class="{name.lower()}" title="{name}">{fragment}</mark>'
        fragments.append(fragment)
    return "".join(fragments)


def _write_review(path: Path, script: dict, review: dict) -> None:
    current = review["rounds"][0]
    claims = current["claims"]
    non_factual = {entry["turn_id"] for entry in current["non_factual_turns"]}
    parts = [
        '<!doctype html><html lang="de"><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        '<title>Podcast factual review</title>',
        '<style>body{font:18px/1.65 system-ui;max-width:900px;margin:40px auto;padding:0 24px;color:#20242a}'
        'mark{color:inherit;padding:1px 0}.contradicted{background:#ffd0cd}.unsupported{background:#ffe6a6}'
        '.unchecked{background:#e4e7eb}article{margin:28px 0}blockquote{border-left:3px solid #aaa;padding-left:16px}'
        'li{margin:12px 0}small{color:#50565e}</style>',
        f'<h1>{escape(script["vote"])}</h1>',
        '<p><a href="podcast.wav">Listen to the podcast</a> · <a href="final-script.md">Original transcript</a></p>',
        f'<p>Review status: <strong>{escape(review["status"])}</strong>. '
        'Automated findings are advisory and may be wrong. The recording and its text were not corrected.</p>',
        '<p><mark class="contradicted">Contradicted</mark>: source conflicts with the claim. '
        '<mark class="unsupported">Unsupported</mark>: sufficient support was not found. '
        '<mark class="unchecked">Unchecked</mark>: the check could not be completed.</p>',
    ]
    for error in review["errors"]:
        parts.append(f'<p>Check incomplete: {escape(error["section"])} ({escape(error["error_type"])}).</p>')
    by_id = {turn["id"]: turn for turn in script["turns"]}
    for section in script["sections"]:
        parts.append(f'<h2>{escape(section["title"])}</h2>')
        for turn_id in section["turn_ids"]:
            turn = by_id[turn_id]
            selected = [claim for claim in claims if claim["turn_id"] == turn_id]
            text = _highlight(turn["text"], selected)
            if not selected and turn_id not in non_factual:
                text = f'<mark class="unchecked" title="Unchecked">{escape(turn["text"])}</mark>'
            parts.append(f'<article><small>{escape(turn_id)} · {escape(turn["speaker"])}</small><p>{text}</p>')
            flagged = [claim for claim in selected if claim.get("label") != 0]
            if flagged:
                parts.append('<ul>')
                for claim in flagged:
                    parts.append(f'<li><strong>{LABELS[claim.get("label")]}</strong>: {escape(claim["text"])}')
                    for evidence in claim.get("evidence", []):
                        parts.append(f'<blockquote>Page {evidence["page"]}: {escape(evidence["text"])}</blockquote>')
                    if not claim.get("evidence"):
                        parts.append('<p><small>No supporting source quotation available.</small></p>')
                    parts.append('</li>')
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
    for index, section in enumerate(script["sections"]):
        if index in review["extracted_sections"]:
            continue
        turns = [by_id[turn_id] for turn_id in section["turn_ids"]]
        try:
            claims, non_factual = _request_validated(
                model, prompts.extraction(script["vote"], turns), review,
                f"post-recording extraction {index + 1}", lambda data: _validate_extraction(data, turns),
            )
        except Exception as error:
            review["errors"].append({"section": section["title"], "error_type": type(error).__name__})
        else:
            for claim in claims:
                claim.update(id=f"c{len(current['claims']) + 1:03d}", passage_ids=[])
                current["claims"].append(claim)
            current["non_factual_turns"].extend(non_factual)
            review["extracted_sections"].append(index)
        write_json(path, review)
    try:
        _verify_round(review, path, Classifier(model), {passage.id: passage for passage in booklet.passages})
    except Exception as error:
        review["errors"].append({"section": "Claim checks", "error_type": type(error).__name__})
    review["status"] = "partial" if review["errors"] else "complete"
    write_json(path, review)
    _write_review(output_dir / "review.html", script, review)
    return review["status"]
