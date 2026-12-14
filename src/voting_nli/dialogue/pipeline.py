"""Verify the final script before publishing a podcast in the CLI or browser."""

from contextlib import contextmanager
import fcntl
import hashlib
import json
from pathlib import Path
from uuid import uuid4

from voting_nli.config import SpeechSettings
from voting_nli.dialogue.audio import MODEL, VOICES, render_audio
from voting_nli.dialogue.podcast import generate_podcast
from voting_nli.dialogue.review import write_verified_review
from voting_nli.dialogue.workflow import write_json


@contextmanager
def podcast_lock(output_dir: Path):
    """Only one process may generate or resume a given recording at a time."""
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with (output_dir.parent / f".{output_dir.name}.lock").open("a") as run_lock:
        try:
            fcntl.flock(run_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError("This podcast run is already active. Wait for it to finish before resuming.") from error
        yield


def create_podcast(pdf_path: Path, vote: str, output_dir: Path, resume: bool = False, *, language: str = "de") -> dict:
    speech = SpeechSettings()
    settings = {"base_url": speech.base_url, "model": MODEL, "voices": VOICES}
    checkpoint = output_dir / "pipeline.json"
    with podcast_lock(output_dir):
        state = {}
        if resume and checkpoint.exists():
            saved = json.loads(checkpoint.read_text(encoding="utf-8"))
            if saved.get("pipeline_version") != 4 or saved.get("speech") != settings:
                raise ValueError("Resume requires the same strict workflow and speech settings.")

        def started(log):
            state.update({key: log[key] for key in ("source", "language", "vote", "model")})
            state.update(pipeline_version=4, speech=settings, stage="verification", status="running")
            write_json(checkpoint, state)

        try:
            verification = generate_podcast(
                pdf_path, vote, output_dir, resume=resume, language=language, on_start=started,
            )
            state.update(stage="audio", result={"review_status": "complete"})
            write_json(checkpoint, state)
            result = _record(verification, resume)
            state.update(stage="complete", status="complete", result=result, audio=result["audio"])
            write_json(checkpoint, state)
            return result
        except BaseException as error:
            if state:
                log = json.loads((output_dir / "verification.json").read_text(encoding="utf-8"))
                state.update(status="failed", error_type=type(error).__name__,
                             needs_review=log["status"] == "needs_review")
                write_json(checkpoint, state)
            raise


def _record(verification: Path, resume: bool) -> dict:
    directory = verification.parent
    digest = hashlib.sha256(verification.read_bytes()).hexdigest()
    audio_path = directory / "podcast.wav"
    result_path = directory / "result.json"
    if resume and result_path.is_file() and audio_path.is_file():
        result = json.loads(result_path.read_text(encoding="utf-8"))
        if result.get("verification_sha256") != digest:
            raise ValueError("Saved recording does not match the verification log.")
    else:
        if audio_path.exists():
            raise ValueError(f"Recording already exists without a completed result: {audio_path}.")
        staged = directory / f".podcast-{uuid4().hex}.wav"
        try:
            audio = render_audio(verification, staged)
            write_verified_review(verification, digest)
            result = {
                "verification": str(verification), "verification_sha256": digest,
                "status": "complete", "review_status": "complete",
                "review": str(directory / "review.html"), "script": str(directory / "final-script.md"),
                "transcript": str(directory / "final-script.md"),
                "audio": {**audio, "path": str(audio_path)},
            }
            write_json(result_path, result)
            staged.replace(audio_path)
        finally:
            staged.unlink(missing_ok=True)
    return result
