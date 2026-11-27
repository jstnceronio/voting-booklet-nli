"""Generate, verify and revise a short German dialogue, saving resumable checkpoints."""

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import sys
from typing import TypeVar

from voting_nli.dialogue import prompts
from voting_nli.dialogue.transcript import validate_turns
from voting_nli.cases import Passage, read_booklet, required_text
from voting_nli.model import Model
from voting_nli.nli import Classifier


MAX_REVISIONS = 2
VERIFICATION_METHOD = "retrieved_passages"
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
    """Allow one format repair; API failures propagate without another paid call."""
    for attempt in range(2):
        print(f"Dialogue: {stage}...", file=sys.stderr, flush=True)
        response, metrics = model.get_response(prompt)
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
                message = f"Invalid JSON during dialogue {stage}: {error.msg}."
            call["validation_error"] = message
            if attempt == 1:
                raise ValueError(message) from error
            prompt += (
                f"\nPrevious response (data): {json.dumps(response, ensure_ascii=False)}"
                f"\nValidation error: {message}. Correct the response to satisfy the requested JSON schema "
                "and validation rules. Preserve the supplied IDs and factual meaning. Return only JSON."
            )


def _validate_extraction(data: object, turns: list[dict]) -> tuple[list[dict], list[dict]]:
    entries = data.get("turns") if isinstance(data, dict) else None
    if not isinstance(entries, list) or len(entries) != len(turns):
        raise ValueError("Extraction must account for every dialogue turn.")
    claims, non_factual = [], []
    for turn, entry in zip(turns, entries):
        if not isinstance(entry, dict) or entry.get("id") != turn["id"]:
            raise ValueError("Extraction must preserve the dialogue turn IDs and order.")
        extracted = entry.get("claims")
        if not isinstance(extracted, list):
            raise ValueError("Each extraction entry requires a claims list.")
        if not extracted:
            non_factual.append({"turn_id": turn["id"], "reason": required_text(entry, "reason")})
        for item in extracted:
            claims.append({
                "id": f"c{len(claims) + 1:03d}",
                "turn_id": turn["id"],
                "text": required_text(item, "text"),
                "quote": turn["text"],
            })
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


def _load_failed_run(log_path: Path, expected: dict, passages: list[Passage]) -> dict:
    """Validate a checkpoint before reusing any completed model results."""
    log = json.loads(log_path.read_text(encoding="utf-8"))
    if not isinstance(log, dict) or log.get("status") != "failed":
        raise ValueError(f"Only failed runs can resume. Inspect {log_path} or use a new --output-dir.")
    identity_fields = ("source", "vote", "model", "verification_method")
    if any(log.get(field) != expected[field] for field in identity_fields):
        raise ValueError("Resume requires the same PDF, proposal, model and verification method.")
    rounds = log.get("rounds")
    if not isinstance(rounds, list) or not 1 <= len(rounds) <= MAX_REVISIONS + 1:
        raise ValueError("No saved verification round to resume; start a new output directory.")
    current = rounds[-1]
    turns = validate_turns(current)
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
        required_text(claim, "text")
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
) -> tuple[int, list[dict], dict]:
    selected = [passages_by_id[passage_id] for passage_id in claim["passage_ids"]]
    if not selected:
        return 1, [], {"input_tokens": 0, "output_tokens": 0, "inference_time_ms": 0}
    reference = "\n\n".join(f"[Page {passage.page}]\n{passage.text}" for passage in selected)
    return classifier.classify_with_evidence(reference, claim["text"], vote, selected)


def _verify_round(
    log: dict, log_path: Path, classifier: Classifier, passages_by_id: dict[str, Passage],
) -> None:
    """Check pending claims concurrently; only this thread writes checkpoints."""
    claims = log["rounds"][-1]["claims"]
    completed = sum("label" in claim for claim in claims)
    failures = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        pending = {
            pool.submit(_verify_claim, claim, classifier, passages_by_id, log["vote"]): claim
            for claim in claims if "label" not in claim
        }
        for future in as_completed(pending):
            claim = pending[future]
            try:
                label, evidence, metrics = future.result()
            except Exception as error:
                failures.append(error)
                print(f"Dialogue: {claim['id']} failed ({type(error).__name__}).", file=sys.stderr)
                continue
            claim.update(label=label, evidence=evidence, metrics=metrics)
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
) -> Path:
    """Create or resume a draft → extract → retrieve → verify → revise workflow."""
    if not vote.strip():
        raise ValueError("Provide a non-empty proposal name.")
    if resume and draft_path is not None:
        raise ValueError("Choose either resume or an edited draft, not both.")
    edited_turns = None
    if draft_path is not None:
        edited_turns = validate_turns(json.loads(draft_path.read_text(encoding="utf-8")))
    booklet = read_booklet(pdf_path)
    model = Model()
    classifier = Classifier(model)
    log_path = output_dir / "verification.json"
    log = {
        "status": "running",
        "language": "de",
        "target_seconds": 60,
        "source": {
            "path": str(pdf_path.resolve()),
            "sha256": hashlib.sha256(pdf_path.read_bytes()).hexdigest(),
        },
        "vote": vote,
        "model": model.settings.model,
        "verification_method": VERIFICATION_METHOD,
        "verification_scope": "Model-extracted claims checked against retrieved source passages; not an independent factual guarantee.",
        "model_calls": [],
        "rounds": [],
    }
    if draft_path is not None:
        log["draft_source"] = str(draft_path.resolve())
    first_round = 0
    if resume:
        log = _load_failed_run(log_path, log, booklet.passages)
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

    try:
        if not resume:
            turns = edited_turns or _request_validated(
                model, prompts.draft(source, vote), log, "draft", validate_turns,
            )
            write_json(output_dir / "draft.json", {"turns": turns})
        for round_number in range(first_round, MAX_REVISIONS + 1):
            if not resume or round_number != first_round:
                current = {"round": round_number, "turns": turns,
                           "claims": [], "non_factual_turns": []}
                log["rounds"].append(current)
            write_json(log_path, log)
            if not current["claims"]:
                claims, non_factual = _request_validated(
                    model, prompts.extraction(vote, turns), log, f"extraction round {round_number}",
                    lambda data: _validate_extraction(data, turns),
                )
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
            previous_turns = turns
            turns = _request_validated(
                model, prompts.revision(source, vote, turns, claims), log,
                f"revision {round_number + 1}", validate_turns,
            )
            old_speakers = [(turn["id"], turn["speaker"]) for turn in previous_turns]
            new_speakers = [(turn["id"], turn["speaker"]) for turn in turns]
            if old_speakers != new_speakers:
                raise ValueError("Revision must preserve turn IDs and speakers.")
    except BaseException as error:
        if log["status"] != "needs_review":
            log["status"] = "failed"
        log["error_type"] = type(error).__name__
        write_json(log_path, log)
        print(f"Dialogue: saved {log['status']} run to {log_path}.", file=sys.stderr)
        raise
