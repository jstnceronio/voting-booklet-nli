"""Argument registration and handlers for the dialogue and audio commands."""

import argparse
import json
from pathlib import Path

from voting_nli.dialogue.audio import VOICES, render_audio
from voting_nli.dialogue.workflow import generate_dialogue


def add_commands(commands: argparse._SubParsersAction) -> None:
    dialogue = commands.add_parser(
        "dialogue", help="Generate and verify a one-minute German dialogue excerpt.",
        description="Save a draft, claim verification log and verified transcript in a new directory.",
        epilog=(
            "Example:\n"
            '  voting-nli dialogue --pdf booklet.pdf --vote "Proposal" --output-dir runs/excerpt\n\n'
            "After an API failure, repeat the command with --resume.\n"
            "To check an edited draft, use --draft edited.json and a new --output-dir.\n"
            "Requires API_KEY, BASE_URL and MODEL in the environment or .env."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    dialogue.add_argument("--pdf", type=Path, required=True, help="Source voting booklet PDF.")
    dialogue.add_argument("--vote", required=True, help="Proposal name from the booklet.")
    dialogue.add_argument("--output-dir", type=Path, required=True, help="New directory for this run.")
    dialogue_input = dialogue.add_mutually_exclusive_group()
    dialogue_input.add_argument(
        "--resume", action="store_true", help="Resume a failed verification run in that directory.",
    )
    dialogue_input.add_argument(
        "--draft", type=Path, help="Check an edited draft JSON instead of generating a new one.",
    )
    dialogue.set_defaults(handler=_run_dialogue)

    audio = commands.add_parser(
        "audio", help="Render a verified excerpt with LLMHub qwen-tts.",
        description=(
            f"Render verified turns with LLMHub. Host: {VOICES['host']}; explainer: {VOICES['explainer']}."
        ),
        epilog=(
            "Example:\n"
            "  voting-nli audio --input runs/excerpt/verification.json --output runs/excerpt/excerpt.wav\n\n"
            "Requires LLMHUB_API_KEY; dialogue/NLI credentials are not needed.\n"
            "Completed turns are cached. Repeat this command after a speech API failure.\n"
            "Existing WAV files are never overwritten; choose a new --output filename."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    audio.add_argument("--input", type=Path, required=True, help="Verified verification.json file.")
    audio.add_argument("--output", type=Path, required=True, help="New WAV output file.")
    audio.set_defaults(
        handler=_run_audio,
        configuration_error=(
            "Invalid speech configuration. Set LLMHUB_API_KEY "
            "in your environment or .env; LLMHUB_BASE_URL is optional."
        ),
    )


def _run_dialogue(args: argparse.Namespace) -> None:
    log_path = generate_dialogue(
        args.pdf, args.vote, args.output_dir, resume=args.resume, draft_path=args.draft,
    )
    print(json.dumps({"verification": str(log_path)}, ensure_ascii=False))


def _run_audio(args: argparse.Namespace) -> None:
    result = render_audio(args.input, args.output)
    print(json.dumps(result, ensure_ascii=False))
