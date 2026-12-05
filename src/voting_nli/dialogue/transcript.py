"""Validate dialogue text and load transcripts approved for speech generation."""

import json
from pathlib import Path

from voting_nli.cases import required_text


VERIFICATION_METHOD = "retrieved_passage_spans_v2"
PODCAST_VERIFICATION_METHOD = "full_booklet_spans_v2"


_LIMITS = {
    "excerpt": (4, 8, 110, 170),
    "section": (4, 8, 90, 200),
    "podcast": (40, 80, 1100, 1700),
}


def validate_script(data: object) -> list[dict]:
    """Validate speech text and speaker structure independently of word targets."""
    turns = data.get("turns") if isinstance(data, dict) else None
    if not isinstance(turns, list) or not turns or len(turns) % 2:
        raise ValueError("Dialogue requires non-empty alternating speaker turns, in pairs.")
    for number, turn in enumerate(turns, start=1):
        if (
            not isinstance(turn, dict)
            or not {"id", "speaker", "text"} <= turn.keys()
            or turn.keys() - {"id", "speaker", "text", "word_count"}
        ):
            raise ValueError("Each turn requires exactly id, speaker and text.")
        expected_speaker = "host" if number % 2 else "explainer"
        if turn["id"] != f"t{number:03d}" or turn["speaker"] != expected_speaker:
            raise ValueError("Use sequential turn IDs and alternate host, explainer.")
        text = required_text(turn, "text")
        if any(marker in text for marker in ("[[", "]]", "**", "`")):
            raise ValueError("Speech control commands and Markdown are not allowed in dialogue text.")
    return [{key: turn[key] for key in ("id", "speaker", "text")} for turn in turns]


def validate_turns(data: object, *, mode: str = "excerpt") -> list[dict]:
    """Validate generated or edited turns without changing the submitted text."""
    if mode not in _LIMITS:
        raise ValueError(f"Unknown dialogue mode: {mode}.")
    turns = validate_script(data)
    minimum, maximum, minimum_words, maximum_words = _LIMITS[mode]
    if not minimum <= len(turns) <= maximum:
        raise ValueError(f"Dialogue requires {minimum}–{maximum} alternating speaker turns, in pairs.")
    words = sum(len(turn["text"].split()) for turn in turns)
    if not minimum_words <= words <= maximum_words:
        raise ValueError(f"Dialogue requires {minimum_words}–{maximum_words} words; received {words}.")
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


def _validate_claim(claim: object, turn_texts: dict[str, str], *, verbatim: bool = False) -> str:
    if not isinstance(claim, dict) or type(claim.get("label")) is not int or claim["label"] != 0:
        raise ValueError("Every final factual claim must be entailed before audio generation.")
    turn_id = required_text(claim, "turn_id")
    if turn_id not in turn_texts:
        raise ValueError(f"Claim refers to an unknown dialogue turn: {turn_id}.")
    if required_text(claim, "quote") != turn_texts[turn_id]:
        raise ValueError("Final claims must link to their original dialogue text.")
    if verbatim and required_text(claim, "text") not in turn_texts[turn_id]:
        raise ValueError("Extracted claims must be verbatim spans of their dialogue turn.")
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
    mode = "excerpt"
    if log.get("format") == "podcast":
        mode = "podcast"
    elif log.get("section"):
        mode = "section"
    turns = validate_turns(final, mode=mode)
    turn_texts = {turn["id"]: turn["text"] for turn in turns}
    claims = final.get("claims")
    if not isinstance(claims, list) or not claims:
        raise ValueError("Verified dialogue must contain checked factual claims.")
    verbatim = log.get("verification_method") in {VERIFICATION_METHOD, PODCAST_VERIFICATION_METHOD}
    checked_turns = {_validate_claim(claim, turn_texts, verbatim=verbatim) for claim in claims}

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
