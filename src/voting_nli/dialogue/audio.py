"""Render verified dialogue with cached LLMHub speech segments."""

import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import wave

from openai import APITimeoutError, OpenAI

from voting_nli.config import SpeechSettings
from voting_nli.dialogue.transcript import load_verified_turns, validate_script


MODEL = "qwen-tts"
VOICES = {"host": "Ono_anna", "explainer": "Ryan"}
SAMPLE_RATE = 24_000
SAMPLE_WIDTH = 2  # 16-bit PCM
PAUSE_SECONDS = 0.25
API_TIMEOUT_SECONDS = 180


class AudioDurationError(ValueError):
    """The synthesized podcast does not meet the required duration."""

    def __init__(self, duration_seconds: float):
        self.duration_seconds = duration_seconds
        super().__init__(
            f"Podcast audio is {duration_seconds:.6f}s; required duration is 480–720s. "
            "Final audio was not published. Speech segments remain cached."
        )


def _read_pcm_frames(path: Path) -> bytes:
    """Read mono PCM, rejecting unsupported, silent or truncated WAV files."""
    try:
        with wave.open(str(path), "rb") as audio:
            supported_format = (
                audio.getnchannels() == 1
                and audio.getsampwidth() == SAMPLE_WIDTH
                and audio.getframerate() == SAMPLE_RATE
                and audio.getcomptype() == "NONE"
            )
            if not supported_format:
                raise ValueError(f"Unexpected speech audio format: {path.name}.")
            frames = audio.readframes(audio.getnframes())
            expected_bytes = audio.getnframes() * SAMPLE_WIDTH
            if not frames or not any(frames) or len(frames) != expected_bytes:
                raise ValueError(f"Speech synthesis produced empty, silent or truncated audio: {path.name}.")
            return frames
    except (wave.Error, EOFError) as error:
        raise ValueError(f"Invalid speech WAV file: {path.name}.") from error


def _speech_frames(
    turn: dict, client: OpenAI, *, base_url: str, cache_dir: Path, temporary_dir: Path,
) -> bytes:
    """Reuse cached speech, or validate a new segment before adding it to the cache."""
    voice = VOICES[turn["speaker"]]
    identity = json.dumps(
        [base_url.rstrip("/"), MODEL, voice, "wav", SAMPLE_RATE, turn["text"]],
        ensure_ascii=False,
    )
    digest = hashlib.sha256(identity.encode()).hexdigest()
    cached_wav = cache_dir / f"{digest}.wav"

    if cached_wav.exists():
        print(f"Using cached speech for {turn['id']} ({voice})...", file=sys.stderr, flush=True)
        return _read_pcm_frames(cached_wav)

    print(f"Speaking {turn['id']} ({voice})...", file=sys.stderr, flush=True)
    try:
        speech = client.audio.speech.create(
            model=MODEL, voice=voice, input=turn["text"], response_format="wav",
        )
    except APITimeoutError as error:
        raise TimeoutError(
            f"LLMHub speech timed out for {turn['id']} (timeout: {API_TIMEOUT_SECONDS} seconds); "
            "request was not retried. Completed turns remain cached."
        ) from error

    downloaded_wav = temporary_dir / "turn.wav"
    downloaded_wav.write_bytes(speech.content)
    frames = _read_pcm_frames(downloaded_wav)
    downloaded_wav.replace(cached_wav)
    return frames


def render_audio(verification_path: Path, output_path: Path) -> dict:
    """Join verified turns into a WAV, publishing the file only after every turn succeeds."""
    turns = load_verified_turns(verification_path)
    full = json.loads(verification_path.read_text(encoding="utf-8")).get("format") == "podcast"
    return render_turns(turns, output_path, full=full)


def render_turns(turns: list[dict], output_path: Path, *, full: bool = False) -> dict:
    """Render validated speech; the draft podcast pipeline measures its own duration."""
    if output_path.suffix.lower() != ".wav":
        raise ValueError("Audio output must use the .wav extension.")
    turns = validate_script({"turns": turns})
    if output_path.exists():
        raise ValueError(f"Audio output already exists: {output_path}. Choose a new --output filename.")

    settings = SpeechSettings()
    cache_dir = output_path.parent / ".speech-cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    silence = bytes(round(SAMPLE_RATE * PAUSE_SECONDS) * SAMPLE_WIDTH)
    client = OpenAI(
        api_key=settings.api_key, base_url=settings.base_url,
        timeout=API_TIMEOUT_SECONDS, max_retries=0,
    )

    with client, TemporaryDirectory(dir=output_path.parent, prefix=".audio.") as directory:
        temporary_dir = Path(directory)
        assembled_wav = temporary_dir / "dialogue.wav"
        with wave.open(str(assembled_wav), "wb") as output:
            output.setnchannels(1)
            output.setsampwidth(SAMPLE_WIDTH)
            output.setframerate(SAMPLE_RATE)
            for index, turn in enumerate(turns):
                frames = _speech_frames(
                    turn, client, base_url=settings.base_url,
                    cache_dir=cache_dir, temporary_dir=temporary_dir,
                )
                if index:
                    output.writeframes(silence)
                output.writeframes(frames)
            frame_count = output.getnframes()
            duration_seconds = frame_count / SAMPLE_RATE
        if full and not 480 * SAMPLE_RATE <= frame_count <= 720 * SAMPLE_RATE:
            raise AudioDurationError(duration_seconds)
        assembled_wav.replace(output_path)

    result = {
        "path": str(output_path),
        "duration_seconds": round(duration_seconds, 3),
        "model": MODEL,
        "voices": VOICES,
    }
    if full:
        result["target_duration_seconds"] = [480, 720]
        result["meets_duration_target"] = True
    return result
