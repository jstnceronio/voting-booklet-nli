"""Generate, verify and revise a short German dialogue, saving resumable checkpoints."""

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import sys
from typing import TypeVar

from voting_nli.dialogue import prompts
from voting_nli.dialogue.transcript import PODCAST_VERIFICATION_METHOD, VERIFICATION_METHOD, validate_turns
from voting_nli.cases import Passage, read_booklet, required_text
from voting_nli.model import Model
from voting_nli.nli import Classifier


MAX_REVISIONS = 2
Validated = TypeVar("Validated")


def write_json(path: Path, value: object) -> None:
    """Replace a checkpoint only after its complete JSON has been written."""
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _request_validated(
    model: Model, prompt: str, log: dict, stage: str,
    validate: Callable[[object], Validated],
) -> Validated:
    """Allow one format repair after the model client's bounded service retries."""
    for attempt in range(2):
        print(f"Dialogue: {stage}...", file=sys.stderr, flush=True)
        response, metrics = model.get_response(prompt, stage=stage)
        call = {"stage": stage, "metrics": metrics, "response": response}
        log["model_calls"].append(call)

        text = (response or "").strip()
        lines = text.splitlines()
        if len(lines) >= 3 and lines[0] in {"```json", "```"} and lines[-1] == "```":
            text = "\n".join(lines[1:-1])
        try:
            return validate(json.loads(text))
        except ValueError as error:
            message = str(error)
            if isinstance(error, json.JSONDecodeError):
                message = (
                    f"Invalid JSON during dialogue {stage}: {error.msg} "
                    f"at line {error.lineno}, column {error.colno}. "
                    "Return exactly one JSON value, without extra closing braces or trailing text."
                )
            call["validation_error"] = message
            if attempt == 1:
                raise ValueError(message) from error
            prompt += (
                f"\nPrevious response (data): {json.dumps(response, ensure_ascii=False)}"
                f"\nValidation error: {message}. Correct the response to satisfy the requested JSON schema "
                "and validation rules. Preserve the supplied IDs and factual meaning. Return only JSON."
            )


def _copy_claim_span(text: str, original: str) -> str | None:
    """Copy source wording, allowing a model-added full stop at a clause boundary."""
    for candidate in (text, text.removesuffix(".")):
        start = original.find(candidate)
        if not candidate or start < 0:
            continue
        end = start + len(candidate)
        if start and original[start - 1].isalnum() and candidate[0].isalnum():
            continue
        if original[end:end + 1].isalnum() and (candidate[-1].isalnum() or candidate.endswith(".")):
            continue
        if candidate[-1].isdigit() and original[end:end + 1] in {".", ","} and original[end + 1:end + 2].isdigit():
            continue
        if candidate == text or original[end:end + 1] in {"", ",", ";", "–", "—"}:
            return original[start:end]
    return None


def _validate_extraction(data: object, turns: list[dict]) -> tuple[list[dict], list[dict]]:
    entries = data.get("turns") if isinstance(data, dict) else None
    if not isinstance(entries, list) or len(entries) != len(turns):
        expected = [turn["id"] for turn in turns]
        received = [entry.get("id") for entry in entries if isinstance(entry, dict)] if isinstance(entries, list) else []
        raise ValueError(
            f"Extraction must account for every dialogue turn. Expected IDs: {expected}; "
            f"received: {received}. Include a separate entry for each question and answer."
        )
    claims, non_factual = [], []
    for turn, entry in zip(turns, entries):
        if not isinstance(entry, dict) or entry.get("id") != turn["id"]:
            raise ValueError("Extraction must preserve the dialogue turn IDs and order.")
        extracted = entry.get("claims")
        if not isinstance(extracted, list):
            raise ValueError("Each extraction entry requires a claims list.")
        if not extracted:
            non_factual.append({"turn_id": turn["id"], "reason": required_text(entry, "reason")})
        first_claim = len(claims)
        for item in extracted:
            if isinstance(item, str):
                item = {"text": item}
            text = required_text(item, "text")
            span = _copy_claim_span(text, turn["text"])
            if span is None:
                # Check all original assertions when extraction rewrites any of them.
                del claims[first_claim:]
                span = turn["text"]
            claims.append({
                "id": f"c{len(claims) + 1:03d}",
                "turn_id": turn["id"],
                "text": span,
                "quote": turn["text"],
            })
            if span == turn["text"]:
                break
    if not claims:
        raise ValueError("No factual claims were extracted; refusing to approve an empty check.")
    return claims, non_factual


def _validate_passage_ids(value: object, source_ids: set[str]) -> list[str]:
    if (
        not isinstance(value, list)
        or len(value) > 5
        or not all(isinstance(item, str) and item in source_ids for item in value)
        or len(set(value)) != len(value)
    ):
        raise ValueError("Each claim requires 0–5 distinct supplied source passage IDs.")
    return value


def _validate_retrieval(data: object, claims: list[dict], passages: list[Passage]) -> list[dict]:
    entries = data.get("claims") if isinstance(data, dict) else None
    if not isinstance(entries, list) or len(entries) != len(claims):
        raise ValueError("Retrieval must account for every extracted claim.")
    source_ids = {passage.id for passage in passages}
    result = []
    for claim, entry in zip(claims, entries):
        if not isinstance(entry, dict) or entry.get("id") != claim["id"]:
            raise ValueError("Retrieval must preserve the claim IDs and order.")
        passage_ids = _validate_passage_ids(entry.get("passage_ids"), source_ids)
        result.append({**claim, "passage_ids": passage_ids})
    return result


def _validate_revision(
    data: object, turns: list[dict], claims: list[dict], passages: list[Passage], *, mode: str,
) -> tuple[list[dict], list[dict]]:
    entries = data.get("replacements") if isinstance(data, dict) else None
    rejected = {claim["turn_id"] for claim in claims if claim["label"] != 0}
    if not isinstance(entries, list) or len(entries) != len(rejected):
        raise ValueError(f"Return exactly one replacement for each rejected turn: {sorted(rejected)}.")
    replacements = {}
    sources = []
    source_ids = {passage.id for passage in passages}
    for entry in entries:
        if not isinstance(entry, dict) or not {"id", "text", "passage_ids"} <= entry.keys():
            raise ValueError("Each replacement requires id, text and passage_ids.")
        turn_id = required_text(entry, "id")
        if turn_id not in rejected or turn_id in replacements:
            raise ValueError("Replace only rejected turns, once each; do not return unaffected turns.")
        replacements[turn_id] = required_text(entry, "text")
        ids = _validate_passage_ids(entry["passage_ids"], source_ids)
        sources.append({"turn_id": turn_id, "passage_ids": ids})
    merged = [{**turn, "text": replacements.get(turn["id"], turn["text"])} for turn in turns]
    return validate_turns({"turns": merged}, mode=mode), sources


def _load_failed_run(log_path: Path, expected: dict, passages: list[Passage]) -> dict:
    """Validate a checkpoint before reusing any completed model results."""
    log = json.loads(log_path.read_text(encoding="utf-8"))
    if not isinstance(log, dict) or log.get("status") != "failed":
        raise ValueError(f"Only failed runs can resume. Inspect {log_path} or use a new --output-dir.")
    identity_fields = ("source", "vote", "model", "verification_method", "section", "language")
    if any(log.get(field) != expected.get(field) for field in identity_fields):
        raise ValueError("Resume requires the same PDF, proposal, model and verification method.")
    rounds = log.get("rounds")
    if not isinstance(rounds, list) or not 0 <= len(rounds) <= MAX_REVISIONS + 1:
        raise ValueError("Invalid saved verification rounds.")
    if not rounds:
        log.setdefault("previous_errors", []).append(log.pop("error_type", "Unknown"))
        log["status"] = "running"
        return log
    current = rounds[-1]
    turns = validate_turns(current, mode="section" if log.get("section") else "excerpt")
    if current.get("round") != len(rounds) - 1 or not isinstance(current.get("claims"), list):
        raise ValueError("Invalid saved verification round.")
    by_id = {turn["id"]: turn["text"] for turn in turns}
    source_ids = {passage.id for passage in passages}
    for claim in current["claims"]:
        if (
            not isinstance(claim, dict)
            or not isinstance(claim.get("turn_id"), str)
            or claim["turn_id"] not in by_id
            or claim.get("quote") != by_id[claim["turn_id"]]
        ):
            raise ValueError("Saved claims must link to the unchanged dialogue turns.")
        if required_text(claim, "text") not in by_id[claim["turn_id"]]:
            raise ValueError("Saved claims must be verbatim spans of their dialogue turn.")
        _validate_passage_ids(claim.get("passage_ids"), source_ids)
        if "label" in claim and (
            type(claim["label"]) is not int
            or claim["label"] not in {0, 1, 2}
            or not isinstance(claim.get("evidence"), list)
            or not isinstance(claim.get("metrics"), dict)
            or (claim["label"] in {0, 2} and not claim["evidence"])
        ):
            raise ValueError("Invalid completed claim in saved verification round.")
    log.setdefault("previous_errors", []).append(log.pop("error_type", "Unknown"))
    log["status"] = "running"
    return log


def _verify_claim(
    claim: dict, classifier: Classifier, passages_by_id: dict[str, Passage], vote: str,
    *, full_booklet: bool = False, claim_context: str | None = None,
) -> tuple[int, list[dict], dict]:
    selected = [passages_by_id[passage_id] for passage_id in claim["passage_ids"]]
    if not selected and not full_booklet:
        return 1, [], {"input_tokens": 0, "output_tokens": 0, "inference_time_ms": 0}
    # Booklet explanations and recommendations often continue on adjoining pages.
    context = list(passages_by_id.values()) if full_booklet else [
        passage for passage in passages_by_id.values()
        if any(abs(passage.page - retrieved.page) <= 2 for retrieved in selected)
    ]
    claim["verification_passage_ids"] = [passage.id for passage in context]
    reference = "\n\n".join(f"[Page {passage.page}]\n{passage.text}" for passage in context)
    return classifier.classify_with_evidence(
        reference, claim["text"], vote, context, claim_context=claim_context or claim.get("quote"),
    )


def _verify_round(
    log: dict, log_path: Path, classifier: Classifier, passages_by_id: dict[str, Passage],
    *, max_workers: int = 4,
) -> None:
    """Check pending claims concurrently; only this thread writes checkpoints."""
    current = log["rounds"][-1]
    claims = current["claims"]
    claim_context = json.dumps(current["turns"], ensure_ascii=False) if current.get("turns") else None
    completed = sum("label" in claim for claim in claims)
    failures = []
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        pending = {}
        for claim in claims:
            if "label" in claim:
                continue
            checked_claim = claim.copy()
            future = pool.submit(
                _verify_claim, checked_claim, classifier, passages_by_id, log["vote"],
                full_booklet=log["verification_method"] == PODCAST_VERIFICATION_METHOD,
                claim_context=claim_context,
            )
            pending[future] = claim, checked_claim
        for future in as_completed(pending):
            claim, checked_claim = pending[future]
            try:
                label, evidence, metrics = future.result()
            except Exception as error:
                failures.append(error)
                detail = f": {error}" if isinstance(error, TimeoutError) else "."
                print(f"Dialogue: {claim['id']} failed ({type(error).__name__}){detail}", file=sys.stderr)
                continue
            claim.update(checked_claim, label=label, evidence=evidence, metrics=metrics)
            completed += 1
            write_json(log_path, log)
            print(
                f"Dialogue: checked {claim['id']}, label={label} ({completed}/{len(claims)}).",
                file=sys.stderr, flush=True,
            )
    if failures:
        raise failures[0]


def generate_dialogue(
    pdf_path: Path, vote: str, output_dir: Path, resume: bool = False,
    draft_path: Path | None = None,
    *, section: dict | None = None, language: str = "de",
) -> Path:
    """Create or resume a draft → extract → retrieve → verify → revise workflow."""
    if not vote.strip():
        raise ValueError("Provide a non-empty proposal name.")
    if resume and draft_path is not None:
        raise ValueError("Choose either resume or an edited draft, not both.")
    def validate(data: object) -> list[dict]:
        return validate_turns(data, mode="section" if section else "excerpt")

    edited_turns = None
    if draft_path is not None:
        edited_turns = validate(json.loads(draft_path.read_text(encoding="utf-8")))
    booklet = read_booklet(pdf_path)
    model = Model()
    classifier = Classifier(model)
    log_path = output_dir / "verification.json"
    log = {
        "status": "running",
        "language": language,
        "target_seconds": 60,
        "source": {
            "path": str(pdf_path.resolve()),
            "sha256": hashlib.sha256(pdf_path.read_bytes()).hexdigest(),
        },
        "vote": vote,
        "model": model.settings.model,
        "verification_method": PODCAST_VERIFICATION_METHOD if section else VERIFICATION_METHOD,
        "verification_scope": (
            "Model-extracted claims checked against the full booklet; not an independent factual guarantee."
            if section else
            "Model-extracted claims checked against retrieved source passages; not an independent factual guarantee."
        ),
        "model_calls": [],
        "rounds": [],
    }
    if draft_path is not None:
        log["draft_source"] = str(draft_path.resolve())
        log["edited_turns"] = edited_turns
    if section is not None:
        log["section"] = section
    first_round = 0
    if resume:
        log = _load_failed_run(log_path, log, booklet.passages)
        if log.get("edited_turns") is not None:
            edited_turns = validate({"turns": log["edited_turns"]})
        if log["rounds"]:
            current = log["rounds"][-1]
            turns = current["turns"]
            first_round = current["round"]
    else:
        try:
            output_dir.mkdir(parents=True, exist_ok=False)
        except FileExistsError as error:
            raise FileExistsError(
                f"Run directory already exists: {output_dir}. "
                "Use --resume for a failed run or choose a new --output-dir."
            ) from error
    source = json.dumps({"vote": vote, "booklet": booklet.reference}, ensure_ascii=False)
    passage_data = json.dumps(
        [{"id": passage.id, "page": passage.page, "text": passage.text} for passage in booklet.passages],
        ensure_ascii=False,
    )
    passages_by_id = {passage.id: passage for passage in booklet.passages}
    resume_round = resume and bool(log["rounds"])

    try:
        if not resume_round:
            turns = edited_turns or _request_validated(
                model, prompts.draft(source, vote, section, language=prompts.LANGUAGES[language]), log, "draft", validate,
            )
            write_json(output_dir / "draft.json", {"turns": turns})
        revision_sources = []
        for round_number in range(first_round, MAX_REVISIONS + 1):
            if not resume_round or round_number != first_round:
                current = {"round": round_number, "turns": turns,
                           "claims": [], "non_factual_turns": [], "revision_sources": revision_sources}
                log["rounds"].append(current)
            write_json(log_path, log)
            if not current["claims"]:
                claims, non_factual = _request_validated(
                    model, prompts.extraction(vote, turns), log, f"extraction round {round_number}",
                    lambda data: _validate_extraction(data, turns),
                )
                if section:
                    claims = [{**claim, "passage_ids": []} for claim in claims]
                else:
                    claims = _request_validated(
                        model, prompts.retrieval(passage_data, claims), log, f"retrieval round {round_number}",
                        lambda data: _validate_retrieval(data, claims, booklet.passages),
                    )
                current.update(claims=claims, non_factual_turns=non_factual)
            write_json(log_path, log)
            _verify_round(log, log_path, classifier, passages_by_id)
            claims = current["claims"]
            if all(claim["label"] == 0 and claim["evidence"] for claim in claims):
                transcript = "\n\n".join(
                    f"**{turn['speaker']} ({turn['id']})**: {turn['text']}" for turn in turns
                )
                (output_dir / "final-script.md").write_text(transcript + "\n", encoding="utf-8")
                log["status"] = "verified"
                write_json(log_path, log)
                return log_path
            if round_number == MAX_REVISIONS:
                log["status"] = "needs_review"
                raise ValueError(f"Unsupported claims remain after two revisions; inspect {log_path}.")
            turns, revision_sources = _request_validated(
                model, prompts.revision(passage_data, vote, turns, claims, section, language=prompts.LANGUAGES[language]), log,
                f"revision {round_number + 1}",
                lambda data: _validate_revision(
                    data, turns, claims, booklet.passages, mode="section" if section else "excerpt",
                ),
            )
    except BaseException as error:
        if log["status"] != "needs_review":
            log["status"] = "failed"
        log["error_type"] = type(error).__name__
        write_json(log_path, log)
        print(f"Dialogue: saved {log['status']} run to {log_path}.", file=sys.stderr)
        raise
