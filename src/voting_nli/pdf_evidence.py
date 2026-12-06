"""Locate verbatim evidence in a PDF and annotate a copy of the source."""

from pathlib import Path
import re
import unicodedata

import pymupdf


def _compact(text: str) -> str:
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", text))


def _line_rects(words: list, selected: set[int]) -> list:
    """Join adjacent selected words on the same line, preserving gaps in evidence."""
    rectangles = []
    previous = -2
    for index in sorted(selected):
        word = words[index]
        rectangle = pymupdf.Rect(word[:4])
        same_line = previous >= 0 and words[previous][5:7] == word[5:7]
        if index == previous + 1 and same_line:
            rectangles[-1] |= rectangle
        else:
            rectangles.append(rectangle)
        previous = index
    return rectangles


def highlight_evidence(pdf: Path, evidence: list[dict]) -> tuple[dict, bytes | None]:
    """Return normalized preview rectangles and an annotated PDF, without editing the source."""
    locations = []
    page_words = {}
    covered_words = {}

    with pymupdf.open(pdf) as document:
        for item in evidence:
            number, quote = item["page"], item["text"]
            if type(number) is not int or not 1 <= number <= len(document) or not isinstance(quote, str):
                raise ValueError("Evidence requires a valid PDF page and original text.")
            page = document[number - 1]
            if number not in page_words:
                words = page.get_text("words", sort=True)
                offsets = []
                parts = []
                cursor = 0
                for word in words:
                    part = _compact(word[4])
                    offsets.append((cursor, cursor + len(part)))
                    parts.append(part)
                    cursor += len(part)
                page_words[number] = words, offsets, "".join(parts)

            words, offsets, text = page_words[number]
            needle = _compact(quote)
            selected = set()
            if needle:
                for match in re.finditer(re.escape(needle), text):
                    selected.update(index for index, (start, end) in enumerate(offsets)
                                    if start < match.end() and end > match.start())
            covered_words.setdefault(number, set()).update(selected)

            rectangles = []
            for rectangle in _line_rects(words, selected):
                # Preview images include page rotation; PDF annotations use unrotated coordinates.
                visible = rectangle * page.rotation_matrix
                visible &= page.rect
                if visible.is_empty:
                    continue
                rectangles.append({
                    "x": (visible.x0 - page.rect.x0) / page.rect.width,
                    "y": (visible.y0 - page.rect.y0) / page.rect.height,
                    "width": visible.width / page.rect.width,
                    "height": visible.height / page.rect.height,
                })
            locations.append({"page": number, "rects": rectangles})

        annotated = False
        for number, selected in covered_words.items():
            if not selected:
                continue
            page = document[number - 1]
            rectangles = _line_rects(page_words[number][0], selected)
            annotation = page.add_highlight_annot(rectangles)
            annotation.set_colors(stroke=(1, 0.82, 0))
            annotation.set_opacity(0.35)
            annotation.update()
            annotated = True

        return {"evidence": locations}, document.tobytes(deflate=True) if annotated else None
