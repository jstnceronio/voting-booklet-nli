# Nachhaltigkeitsinitiative

[Listen to the episode](podcast.wav) · [Read the dialogue](final-script.md) · [Inspect the evidence](review.html)

This German conversation covers the first proposal in the [14 June 2026 booklet](../../booklets/2026_06_14_de.pdf). It runs **8 minutes 25.75 seconds** and contains 64 speaker turns across ten sections.

## How this recording was made

The input was an [edited draft](draft.json) based on the earlier [advisory episode](../podcast/final-script.md) and the official booklet. A coding assistant rewrote the dialogue, including the 9.5 million threshold on page 11, and edited sections where automatic revision failed. This was a supervised run. The archived section logs cover the accepted drafts, not every discarded attempt.

Apertus v1.5 70B checked each section against the booklet. The assistant identified one sentence about recruitment that the extractor missed in turn t014. The same NLI and evidence checks evaluated it separately with the original dialogue context. It appears as c011 in the [combined log](verification.json). All 39 checked claims received entailment labels with source quotations before speech synthesis. This is a model assessment. Extraction can miss facts and a cited passage can provide incomplete support.

For a concrete example, compare the earlier turn t016 with the revised turn t022. Claim c015 cites pages 11 and 12. The change from nine to nine and a half million was an editorial correction followed by verification.

## Inspect or reproduce

Open the HTML review locally and expand a claim to see its source pages. Each section under [sections](sections/) contains the input turns and verification log. The archive uses relative paths in place of local workspace paths. The WAV was checked against the cached speech segments in transcript order.

Run from the repository root with the credentials described in the [setup guide](../../../README.md). Choose a fresh directory for the new run. Model responses and speech durations may vary.

```sh
PYTHONPATH=src uv run --no-sync python -m voting_nli dialogue --full \
  --pdf data/booklets/2026_06_14_de.pdf --vote Nachhaltigkeitsinitiative \
  --draft data/examples/verified-podcast/draft.json --output-dir runs/recheck-sustainability
PYTHONPATH=src uv run --no-sync python -m voting_nli podcast --resume \
  --pdf data/booklets/2026_06_14_de.pdf --vote Nachhaltigkeitsinitiative \
  --output-dir runs/recheck-sustainability
```

The commands run automatic extraction. Inspect it for omissions before recording. The supplemental sentence in this archive was checked separately.
