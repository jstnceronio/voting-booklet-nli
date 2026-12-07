"""Application entry point: compose feature commands and report shared errors."""

import argparse
from importlib.metadata import version

from openai import OpenAIError
from pydantic import ValidationError

from voting_nli.dialogue.cli import add_commands as add_dialogue_commands
from voting_nli.nli.cli import add_commands as add_nli_commands


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="voting-nli",
        description="Check claims and generate voting-booklet podcasts with a factual review.",
        epilog=(
            "Examples:\n"
            "  voting-nli batch --input cases.jsonl --output runs/predictions.jsonl\n"
            '  voting-nli check --pdf booklet.pdf --claim "The vote is in June."\n'
            '  voting-nli podcast --pdf booklet.pdf --vote "Proposal" --output-dir runs/podcast\n'
            '  voting-nli dialogue --pdf booklet.pdf --vote "Proposal" --output-dir runs/excerpt\n'
            "  voting-nli audio --input runs/excerpt/verification.json --output runs/excerpt/excerpt.wav\n\n"
            "Run voting-nli COMMAND --help for command options.\n"
            "NLI/dialogue requests require API_KEY, BASE_URL and MODEL.\n"
            "Speech requests require LLMHUB_API_KEY. Use the environment or .env."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {version('voting-nli')}"
    )
    parser.set_defaults(
        configuration_error=(
            "Invalid model configuration. Set API_KEY, BASE_URL "
            "and MODEL in your environment or .env."
        )
    )
    commands = parser.add_subparsers(dest="command", title="commands")
    add_nli_commands(commands)
    add_dialogue_commands(commands)
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return

    try:
        args.handler(args)
    except argparse.ArgumentError as error:
        parser.error(str(error))
    except ValidationError:
        parser.exit(1, f"voting-nli: error: {args.configuration_error}\n")
    except (ValueError, OSError, RuntimeError, OpenAIError) as error:
        parser.exit(1, f"voting-nli: error: {error}\n")
    except KeyboardInterrupt:
        parser.exit(130, "\nvoting-nli: interrupted.\n")


if __name__ == "__main__":
    main()
