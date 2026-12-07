.DEFAULT_GOAL := help
.PHONY: setup test help ui

ui:
	cd prototype && npm run build
	PYTHONPATH=src uv run --no-sync python -m voting_nli.web

setup:
	uv sync --locked --no-editable --inexact --reinstall-package voting-nli

test:
	API_KEY=test BASE_URL=https://example.invalid MODEL=test PYTHONPATH=src uv run --no-sync python -m unittest discover -s tests -v

help:
	PYTHONPATH=src uv run --no-sync python -m voting_nli --help
