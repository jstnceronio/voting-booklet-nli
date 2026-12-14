"""Build a complete podcast from ten independently verified, resumable sections."""

from collections.abc import Callable
import hashlib
import json
from pathlib import Path
import sys

from voting_nli.config import Settings
from voting_nli.dialogue.prompts import LANGUAGES
from voting_nli.dialogue.transcript import load_verified_turns, validate_turns
from voting_nli.dialogue.workflow import PODCAST_VERIFICATION_METHOD, generate_dialogue, write_json


SECTION_TITLES = {
    "fr": ("Introduction", "Contexte", "Droit en vigueur", "Modifications proposées",
           "Effets pratiques", "Arguments pour", "Arguments contre", "Recommandations officielles",
           "Questions ouvertes et limites", "Résumé", "Approfondissement et récapitulatif"),
    "it": ("Introduzione", "Contesto", "Diritto vigente", "Modifiche proposte",
           "Effetti pratici", "Argomenti a favore", "Argomenti contrari", "Raccomandazioni ufficiali",
           "Questioni aperte e limiti", "Riepilogo", "Approfondimento e riepilogo"),
    "en": ("Introduction", "Background", "Current law", "Proposed changes", "Practical implications",
           "Arguments for", "Arguments against", "Official recommendations",
           "Open questions and limits", "Summary", "Further discussion and recap"),
}


SECTIONS = (
    ("Einstieg", "Introduce the selected proposal and the question voters decide, without a vote outcome."),
    ("Hintergrund", "Explain why this proposal is being put to a vote and the relevant background."),
    ("Geltendes Recht", "Explain the current rules, clearly distinguishing them from the proposed changes."),
    ("Vorgeschlagene Änderungen", "Explain the central changes in the proposal precisely and accessibly."),
    ("Praktische Bedeutung", "Explain who is affected and source-supported practical consequences; distinguish forecasts from facts."),
    ("Argumente dafür", "Fairly explain the central arguments in favour, attributing them to their authors."),
    ("Argumente dagegen", "Fairly explain the central arguments against, attributing them to their authors."),
    ("Offizielle Empfehlungen", "State the official recommendations and their source-supported reasoning; distinguish the positions."),
    ("Offene Fragen und Grenzen", "Explain important conditions, uncertainties and caveats from the booklet. Do not invent missing information."),
    ("Zusammenfassung", "Recap the choice and the key tradeoffs on both sides. Close neutrally, without telling listeners how to vote."),
)


def _validate_sections(data: object) -> list[dict]:
    sections = data.get("sections") if isinstance(data, dict) else None
    if not isinstance(sections, list) or not 1 <= len(sections) <= len(SECTIONS):
        raise ValueError("A podcast draft requires a sections list in the original order.")
    for section, (title, _) in zip(sections, SECTIONS):
        if not isinstance(section, dict) or section.get("title") != title:
            raise ValueError("Edited podcast sections must preserve their original titles and order.")
        validate_turns(section, mode="section")
    return sections


def _append_section(final: dict, section: dict) -> list[str]:
    """Give local turns and claims unique IDs in the combined verification round."""
    turn_ids = {}
    for turn in section["turns"]:
        global_id = f"t{len(final['turns']) + 1:03d}"
        turn_ids[turn["id"]] = global_id
        final["turns"].append({**turn, "id": global_id})
    for claim in section["claims"]:
        final["claims"].append({
            **claim, "id": f"c{len(final['claims']) + 1:03d}",
            "turn_id": turn_ids[claim["turn_id"]],
        })
    for entry in section["non_factual_turns"]:
        final["non_factual_turns"].append({**entry, "turn_id": turn_ids[entry["turn_id"]]})
    return list(turn_ids.values())


def generate_podcast(
    pdf_path: Path, vote: str, output_dir: Path, resume: bool = False,
    draft_path: Path | None = None,
    *, target_words: int = 1400, language: str = "de", on_start: Callable[[dict], None] | None = None,
) -> Path:
    """Reuse completed sections; publish a combined transcript only when all pass."""
    if not vote.strip():
        raise ValueError("Provide a non-empty proposal name.")
    if resume and draft_path is not None:
        raise ValueError("Choose either resume or an edited draft, not both.")
    if type(target_words) is not int or not 1100 <= target_words <= 1700:
        raise ValueError("Podcast word target must be between 1100 and 1700.")
    if language not in LANGUAGES:
        raise ValueError(f"Unknown podcast language: {language}.")
    edited = _validate_sections(json.loads(draft_path.read_text(encoding="utf-8"))) if draft_path is not None else []
    identity = {
        "source": {"path": str(pdf_path.resolve()), "sha256": hashlib.sha256(pdf_path.read_bytes()).hexdigest()},
        "vote": vote, "model": Settings().model,
        "verification_method": PODCAST_VERIFICATION_METHOD,
        "format": "podcast", "section_plan": [list(section) for section in SECTIONS],
        "target_words": target_words, "language": language,
    }
    log_path = output_dir / "verification.json"
    if resume:
        log = json.loads(log_path.read_text(encoding="utf-8"))
        if not isinstance(log, dict) or log.get("status") not in {"running", "failed", "verified"}:
            raise ValueError("Only interrupted or failed podcasts can resume; choose a new --output-dir.")
        if any(log.get(key) != value for key, value in identity.items()):
            raise ValueError("Resume requires the same PDF, proposal, language, model and section plan.")
        if log["status"] == "verified":
            load_verified_turns(log_path)
            if on_start:
                on_start(log)
            return log_path
        edited = log.get("edited_sections", [])
        if edited:
            _validate_sections({"sections": edited})
        log.setdefault("previous_errors", []).append(log.pop("error_type", "Unknown"))
    else:
        try:
            output_dir.mkdir(parents=True, exist_ok=False)
        except FileExistsError as error:
            raise FileExistsError(
                f"Run directory already exists: {output_dir}. "
                "Use --resume for a failed run or choose a new --output-dir."
            ) from error
        log = {**identity, "target_seconds": 600,
               "edited_sections": edited, "sections": [], "rounds": []}
    log["status"] = "running"
    log["sections"] = []
    write_json(log_path, log)
    if on_start:
        on_start(log)
    final = {"round": 0, "turns": [], "claims": [], "non_factual_turns": []}
    drafts = []
    section_log = {}
    try:
        for index, (title, brief) in enumerate(SECTIONS):
            print(f"Podcast: section {index + 1}/{len(SECTIONS)} — {title}.", file=sys.stderr, flush=True)
            context = {
                "title": title, "brief": brief, "previous_dialogue": final["turns"],
                "target_words": round(target_words / len(SECTIONS)),
            }
            section_dir = output_dir / "sections" / f"{index + 1:02d}"
            section_path = section_dir / "verification.json"
            section_log = json.loads(section_path.read_text(encoding="utf-8")) if section_path.exists() else {}
            if section_log:
                expected = {key: identity[key] for key in ("source", "vote", "model", "verification_method", "language")}
                if index < len(edited):
                    expected["edited_turns"] = edited[index]["turns"]
                    # An independently checked draft never used previous dialogue for generation.
                    if section_log.get("section", {}).get("previous_dialogue") == []:
                        context["previous_dialogue"] = []
                expected["section"] = context
                if any(section_log.get(key) != value for key, value in expected.items()):
                    raise ValueError(f"Saved section {index + 1} does not match this podcast.")
            if section_log.get("status") != "verified":
                section_draft = None
                if index < len(edited):
                    section_draft = output_dir / f"edited-section-{index + 1:02d}.json"
                    write_json(section_draft, edited[index])
                generate_dialogue(
                    pdf_path, vote, section_dir, resume=bool(section_log),
                    draft_path=section_draft if not section_log else None, section=context, language=language,
                )
                section_log = json.loads(section_path.read_text(encoding="utf-8"))
            load_verified_turns(section_path)
            turn_ids = _append_section(final, section_log["rounds"][-1])
            draft = json.loads((section_dir / "draft.json").read_text(encoding="utf-8"))
            drafts.append({"title": title, "turns": draft["turns"]})
            write_json(output_dir / "draft.json", {"sections": drafts + edited[len(drafts):]})
            log["sections"] = log["sections"][:index] + [{
                "title": title, "verification": str(section_path.relative_to(output_dir)), "turn_ids": turn_ids,
            }]
            write_json(log_path, log)

        validate_turns(final, mode="podcast")
        log.update(status="verified", rounds=[final])
        write_json(log_path, log)
        load_verified_turns(log_path)
        by_id = {turn["id"]: turn for turn in final["turns"]}
        paragraphs = []
        for index, section in enumerate(log["sections"]):
            title = SECTION_TITLES[language][index] if language in SECTION_TITLES else section["title"]
            paragraphs.append(f"## {title}")
            for turn_id in section["turn_ids"]:
                turn = by_id[turn_id]
                paragraphs.append(f"**{turn['speaker']} ({turn_id})**: {turn['text']}")
        script_path = output_dir / "final-script.md"
        temporary = script_path.with_suffix(".tmp")
        temporary.write_text("\n\n".join(paragraphs) + "\n", encoding="utf-8")
        temporary.replace(script_path)
        return log_path
    except BaseException as error:
        if section_path.exists():
            section_log = json.loads(section_path.read_text(encoding="utf-8"))
            if section_log.get("rounds") and len(drafts) == index:
                drafts.append({"title": title, "turns": section_log["rounds"][-1]["turns"]})
                write_json(output_dir / "draft.json", {"sections": drafts + edited[len(drafts):]})
        log["status"] = "needs_review" if section_log.get("status") == "needs_review" else "failed"
        log["error_type"] = type(error).__name__
        write_json(log_path, log)
        print(f"Podcast: saved {log['status']} run to {log_path}.", file=sys.stderr)
        raise
