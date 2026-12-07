"""Generate the recording first, then review its unchanged transcript."""

import fcntl
import hashlib
import json
from pathlib import Path
import sys
import wave

from voting_nli.cases import read_booklet, required_text
from voting_nli.config import Settings, SpeechSettings
from voting_nli.dialogue import prompts
from voting_nli.dialogue.audio import MODEL as SPEECH_MODEL, SAMPLE_RATE, VOICES, _read_pcm_frames, render_turns
from voting_nli.dialogue.podcast import SECTIONS
from voting_nli.dialogue.review import review_podcast
from voting_nli.dialogue.transcript import validate_script
from voting_nli.dialogue.workflow import _request_validated, write_json
from voting_nli.model import Model


MINIMUM_SECONDS = 480
TARGET_SECONDS = 540
# Recent first recordings at 120 words per section ran roughly 5½–6¼ minutes.
INITIAL_SECTION_WORDS = 180
LANGUAGES = {"de": "German", "fr": "French", "it": "Italian", "en": "English"}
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


def _validate_generated_section(data: object) -> list[dict]:
    # Generated IDs are bookkeeping; Python assigns them without changing speech or speakers.
    if isinstance(data, dict) and isinstance(data.get("turns"), list):
        turns = data["turns"]
        if len(turns) >= 3 and len(turns) % 2 and all(
            isinstance(turn, dict)
            and turn.get("speaker") == "explainer"
            and {"id", "speaker", "text"} <= turn.keys() <= {"id", "speaker", "text", "word_count"}
            for turn in turns[-2:]
        ):
            # The model can put the recap in a separate entry for the same speaker.
            answer, recap = turns[-2:]
            text = f"{required_text(answer, 'text')} {required_text(recap, 'text')}"
            turns = [*turns[:-2], {**answer, "text": text}]
        if len(turns) % 2:
            raise ValueError(
                f"Received {len(turns)} turns. Return six turns in three host/explainer pairs. "
                "Put any recap or closing in the final explainer turn instead of adding a host turn."
            )
        data = {**data, "turns": [
            {**turn, "id": f"t{number:03d}"} if isinstance(turn, dict) and "id" in turn else turn
            for number, turn in enumerate(turns, start=1)
        ]}
    return validate_script(data)


def _save_script(path: Path, script: dict) -> None:
    write_json(path, script)
    by_id = {turn["id"]: turn for turn in script["turns"]}
    paragraphs = []
    for section in script["sections"]:
        paragraphs.append(f"## {section['title']}")
        for turn_id in section["turn_ids"]:
            turn = by_id[turn_id]
            paragraphs.append(f"**{turn['speaker']} ({turn_id})**: {turn['text']}")
    temporary = path.parent / "final-script.tmp"
    temporary.write_text("\n\n".join(paragraphs) + "\n", encoding="utf-8")
    temporary.replace(path.parent / "final-script.md")


def create_podcast(pdf_path: Path, vote: str, output_dir: Path, resume: bool = False, *, language: str = "de") -> dict:
    """Only one process may generate or resume a given recording at a time."""
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with (output_dir.parent / f".{output_dir.name}.lock").open("a") as run_lock:
        try:
            fcntl.flock(run_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError("This podcast run is already active. Wait for it to finish before resuming.") from error
        return _create_podcast(pdf_path, vote, output_dir, resume=resume, language=language)


def _create_podcast(pdf_path: Path, vote: str, output_dir: Path, resume: bool = False, *, language: str = "de") -> dict:
    """Checkpoint generation and speech; factual findings never block the recording."""
    if not vote.strip():
        raise ValueError("Provide a non-empty proposal name.")
    language_name = LANGUAGES[language]
    speech = SpeechSettings()
    identity = {
        "source": {"path": str(pdf_path.resolve()), "sha256": hashlib.sha256(pdf_path.read_bytes()).hexdigest()},
        "vote": vote, "model": Settings().model, "pipeline_version": 3,
        "speech": {"base_url": speech.base_url, "model": SPEECH_MODEL, "voices": VOICES},
    }
    state_path = output_dir / "pipeline.json"
    script_path = output_dir / "draft.json"
    audio_path = output_dir / "podcast.wav"
    if resume:
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if (
            not isinstance(state, dict) or state.get("language", "de") != language
            or any(state.get(key) != value for key, value in identity.items())
        ):
            raise ValueError("Resume requires the same PDF, language, proposal, model, speech settings and pipeline version. Use a new --output-dir for older runs.")
        script = json.loads(script_path.read_text(encoding="utf-8"))
        if not isinstance(script, dict) or any(script.get(key) != identity[key] for key in ("source", "vote", "model")):
            raise ValueError("Saved script does not match this podcast.")
        if script.get("turns"):
            validate_script(script)
        if [turn_id for section in script["sections"] for turn_id in section["turn_ids"]] != [turn["id"] for turn in script["turns"]]:
            raise ValueError("Saved sections must account for all dialogue turns in order.")
    else:
        try:
            output_dir.mkdir(parents=True, exist_ok=False)
        except FileExistsError as error:
            raise FileExistsError(f"Run directory already exists: {output_dir}. Use --resume or a new --output-dir.") from error
        state = {**identity, "language": language, "status": "running", "stage": "dialogue", "model_calls": [], "duration_history": []}
        script = {key: identity[key] for key in ("source", "vote", "model")}
        script.update(language=language, format="podcast", status="draft", turns=[], sections=[])
        _save_script(script_path, script)
        write_json(state_path, state)

    digest = hashlib.sha256(script_path.read_bytes()).hexdigest()
    if audio_path.exists():
        if state.get("audio_script_sha256") != digest:
            raise ValueError("The script changed after speech generation. Use a new --output-dir.")
        _read_pcm_frames(audio_path)
        with wave.open(str(audio_path), "rb") as audio:
            if audio.getnframes() < MINIMUM_SECONDS * SAMPLE_RATE:
                raise ValueError("Saved podcast is shorter than eight minutes.")
            state["audio"]["duration_seconds"] = round(audio.getnframes() / SAMPLE_RATE, 3)
        if state.get("status") == "complete" and state["result"].get("review_status") == "complete":
            state["result"]["audio"] = state["audio"]
            write_json(state_path, state)
            return state["result"]

    booklet = read_booklet(pdf_path)
    model = Model()
    source = json.dumps({"vote": vote, "booklet": booklet.reference}, ensure_ascii=False)

    def append_section(title: str, brief: str, target_words: int) -> None:
        context = {"title": title, "brief": brief, "previous_dialogue": script["turns"], "target_words": target_words}
        turns = _request_validated(
            model, prompts.draft(source, vote, context, language=language_name), state,
            f"draft section {len(script['sections']) + 1}", _validate_generated_section,
        )
        turn_ids = []
        for turn in turns:
            turn_id = f"t{len(script['turns']) + 1:03d}"
            script["turns"].append({**turn, "id": turn_id})
            turn_ids.append(turn_id)
        script["sections"].append({"title": title, "turn_ids": turn_ids})
        _save_script(script_path, script)
        write_json(state_path, state)

    titles = SECTION_TITLES.get(language, (*[title for title, _ in SECTIONS], "Vertiefung und Rückblick"))
    sections = list(zip(titles, (brief for _, brief in SECTIONS)))
    try:
        if not audio_path.exists():
            state.update(status="running", stage="dialogue")
            write_json(state_path, state)
            for title, brief in sections[len(script["sections"]):]:
                append_section(title, brief, INITIAL_SECTION_WORDS)
            validate_script(script)
            state["stage"] = "audio"
            write_json(state_path, state)
            while True:
                digest = hashlib.sha256(script_path.read_bytes()).hexdigest()
                candidate = output_dir / f"speech-{digest}.wav"
                if not candidate.exists():
                    render_turns(script["turns"], candidate)
                else:
                    _read_pcm_frames(candidate)
                with wave.open(str(candidate), "rb") as audio:
                    frames = audio.getnframes()
                    duration = frames / SAMPLE_RATE
                state["duration_history"].append({"script_sha256": digest, "duration_seconds": duration})
                write_json(state_path, state)
                if frames >= MINIMUM_SECONDS * SAMPLE_RATE:
                    state["audio_script_sha256"] = digest
                    state["audio"] = {
                        "path": str(audio_path), "duration_seconds": round(duration, 3),
                        "model": SPEECH_MODEL, "voices": VOICES,
                        "minimum_duration_seconds": MINIMUM_SECONDS, "meets_duration_target": True,
                    }
                    write_json(state_path, state)
                    candidate.replace(audio_path)
                    print(f"Podcast: recording ready — {duration:.3f}s at {audio_path}.", file=sys.stderr, flush=True)
                    break
                word_count = sum(len(turn["text"].split()) for turn in script["turns"])
                target_words = max(140, min(400, round(word_count * (TARGET_SECONDS - duration) / duration)))
                print(f"Podcast: {duration:.3f}s; adding substantive dialogue to reach eight minutes.", file=sys.stderr, flush=True)
                append_section(
                    titles[-1],
                    "Add a source-supported follow-up discussion with useful detail not yet explained. End with a neutral recap of the choice. Do not repeat existing sentences or invent facts to fill time.",
                    target_words,
                )
    except BaseException as error:
        state.update(status="failed", error_type=type(error).__name__)
        write_json(state_path, state)
        raise

    result = {
        "status": "complete", "script": str(output_dir / "final-script.md"),
        "audio": state["audio"], "review": str(output_dir / "review.html"), "review_status": "pending",
    }
    state.update(status="complete", stage="review", result=result)
    state.pop("error_type", None)
    write_json(state_path, state)
    try:
        result["review_status"] = review_podcast(script, script_path, booklet, model, output_dir)
    except Exception as error:
        result.update(review_status="failed", review_error=type(error).__name__)
        print(f"Podcast: review failed ({type(error).__name__}); the recording is available.", file=sys.stderr, flush=True)
    state.update(stage="complete", result=result)
    write_json(state_path, state)
    return result
