"""Validate dialogue text and load transcripts approved for speech generation."""

import json
from pathlib import Path

from voting_nli.cases import required_text


def validate_turns(data: object) -> list[dict]:
    """Validate generated or edited turns without changing the submitted text."""
    turns = data.get("turns") if isinstance(data, dict) else None
    if not isinstance(turns, list) or not 4 <= len(turns) <= 8 or len(turns) % 2:
        raise ValueError("Dialogue requires 4, 6 or 8 alternating speaker turns.")
    for number, turn in enumerate(turns, start=1):
        if not isinstance(turn, dict) or turn.keys() != {"id", "speaker", "text"}:
            raise ValueError("Each turn requires exactly id, speaker and text.")
        expected_speaker = "host" if number % 2 else "explainer"
        if turn["id"] != f"t{number:03d}" or turn["speaker"] != expected_speaker:
            raise ValueError("Use sequential turn IDs and alternate host, explainer.")
        text = required_text(turn, "text")
        if any(marker in text for marker in ("[[", "]]", "**", "`")):
            raise ValueError("Speech control commands and Markdown are not allowed in dialogue text.")
    words = sum(len(turn["text"].split()) for turn in turns)
    if not 110 <= words <= 170:
        raise ValueError(f"One-minute dialogue requires 110–170 words; received {words}.")
    return turns


def _validate_evidence(evidence: object) -> None:
    if not isinstance(evidence, list) or not evidence:
        raise ValueError("Each verified claim requires at least one evidence quotation.")
    for quotation in evidence:
        if not isinstance(quotation, dict):
            raise ValueError("Evidence quotations require page and text fields.")
        page = quotation.get("page")
        if type(page) is not int or page < 1:
            raise ValueError("Evidence page numbers must be positive integers.")
        required_text(quotation, "text")


def _validate_claim(claim: object, turn_texts: dict[str, str]) -> str:
    if not isinstance(claim, dict) or type(claim.get("label")) is not int or claim["label"] != 0:
        raise ValueError("Every final factual claim must be entailed before audio generation.")
    turn_id = required_text(claim, "turn_id")
    if turn_id not in turn_texts:
        raise ValueError(f"Claim refers to an unknown dialogue turn: {turn_id}.")
    if required_text(claim, "quote") != turn_texts[turn_id]:
        raise ValueError("Final claims must link to their original dialogue text.")
    _validate_evidence(claim.get("evidence"))
    return turn_id


def load_verified_turns(path: Path) -> list[dict]:
    """Reject incomplete or edited verification logs before any speech API call."""
    log = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(log, dict) or log.get("status") != "verified":
        raise ValueError("Audio requires a successfully verified dialogue log.")
    rounds = log.get("rounds")
    if not isinstance(rounds, list) or not rounds:
        raise ValueError("Audio requires a successfully verified dialogue log.")

    final = rounds[-1]
    turns = validate_turns(final)
    turn_texts = {turn["id"]: turn["text"] for turn in turns}
    claims = final.get("claims")
    if not isinstance(claims, list) or not claims:
        raise ValueError("Verified dialogue must contain checked factual claims.")
    checked_turns = {_validate_claim(claim, turn_texts) for claim in claims}

    non_factual_turns = final.get("non_factual_turns")
    if not isinstance(non_factual_turns, list):
        raise ValueError("Verification must account for non-factual turns.")
    for entry in non_factual_turns:
        turn_id = required_text(entry, "turn_id")
        if turn_id not in turn_texts:
            raise ValueError(f"Non-factual entry refers to an unknown dialogue turn: {turn_id}.")
        required_text(entry, "reason")
        checked_turns.add(turn_id)
    if checked_turns != set(turn_texts):
        raise ValueError("Every final dialogue turn must be accounted for in verification.")
    return turns
