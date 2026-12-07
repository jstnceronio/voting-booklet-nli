"""Match real PDF text geometry without modifying the original document."""

import hashlib
from pathlib import Path
import tempfile
import unittest

import pymupdf

from voting_nli.cases import read_booklet
from voting_nli.pdf_evidence import highlight_evidence


class PdfEvidenceTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.pdf = Path(temporary.name) / 'source.pdf'
        with pymupdf.open() as document:
            page = document.new_page(width=400, height=600)
            page.insert_text((30, 50), 'Einleitung ohne Bezug.\nDie Kosten steigen.\nWeitere Angaben folgen.')
            page = document.new_page(width=400, height=600)
            page.insert_text((30, 50), 'Eine andere Vorlage.')
            document.save(self.pdf)

    def test_exact_excerpt_marks_only_its_words_and_preserves_the_original(self):
        before = self.pdf.read_bytes()
        data, annotated = highlight_evidence(self.pdf, [{'page': 1, 'text': 'Die Kosten steigen.'}])
        self.assertEqual(self.pdf.read_bytes(), before)
        self.assertTrue(annotated.startswith(b'%PDF'))
        self.assertEqual(len(data['evidence'][0]['rects']), 1)
        rectangle = data['evidence'][0]['rects'][0]
        with pymupdf.open(stream=annotated, filetype='pdf') as document:
            page = document[0]
            annotations = list(page.annots())
            self.assertEqual(len(annotations), 1)
            self.assertEqual(annotations[0].type[1], 'Highlight')
            self.assertIsNone(document[1].first_annot)
            bounds = pymupdf.Rect(rectangle['x'] * page.rect.width, rectangle['y'] * page.rect.height,
                                  (rectangle['x'] + rectangle['width']) * page.rect.width,
                                  (rectangle['y'] + rectangle['height']) * page.rect.height)
            self.assertEqual(page.get_textbox(bounds).strip(), 'Die Kosten steigen.')

    def test_wrapped_text_and_overlapping_evidence_do_not_double_highlight(self):
        text = read_booklet(self.pdf).passages[0].text
        data, annotated = highlight_evidence(self.pdf, [
            {'page': 1, 'text': text},
            {'page': 1, 'text': 'Die Kosten steigen.\nWeitere Angaben folgen.'},
        ])
        self.assertEqual(len(data['evidence'][0]['rects']), 3)
        self.assertEqual(len(data['evidence'][1]['rects']), 2)
        with pymupdf.open(stream=annotated, filetype='pdf') as document:
            page = document[0]
            annotation = page.first_annot
            self.assertEqual(len(annotation.vertices), 3 * 4)
            self.assertIsNone(annotation.next)

    def test_missing_and_empty_evidence_never_marks_unrelated_text(self):
        for evidence in ([], [{'page': 1, 'text': 'Unbekannter Beleg.'}], [{'page': 2, 'text': 'Die Kosten steigen.'}]):
            data, annotated = highlight_evidence(self.pdf, evidence)
            self.assertIsNone(annotated)
            self.assertTrue(all(not item['rects'] for item in data['evidence']))

    def test_rotation_uses_display_coordinates_for_preview_and_native_coordinates_for_pdf(self):
        with pymupdf.open(self.pdf) as document:
            document[0].set_rotation(90)
            rotated = self.pdf.with_name('rotated.pdf')
            document.save(rotated)
        data, annotated = highlight_evidence(rotated, [{'page': 1, 'text': 'Die Kosten steigen.'}])
        rectangle = data['evidence'][0]['rects'][0]
        self.assertGreater(rectangle['height'], rectangle['width'])
        self.assertTrue(all(0 <= value <= 1 for value in rectangle.values()))
        with pymupdf.open(stream=annotated, filetype='pdf') as document:
            page = document[0]
            self.assertEqual(page.rotation, 90)
            self.assertIsNotNone(page.first_annot)

    def test_invalid_page_is_rejected(self):
        for number in (0, -1, 3, True, '1'):
            with self.assertRaises(ValueError):
                highlight_evidence(self.pdf, [{'page': number, 'text': 'Die Kosten steigen.'}])

    def test_included_booklet_passages_and_excerpts_can_all_be_located(self):
        pdf = Path(__file__).resolve().parents[1] / 'data/booklets/2026_06_14_de.pdf'
        if not pdf.is_file():
            self.skipTest('Bundled booklet is not available')
        original_hash = hashlib.sha256(pdf.read_bytes()).digest()
        evidence = [{'page': passage.page, 'text': passage.text} for passage in read_booklet(pdf).passages]
        data, annotated = highlight_evidence(pdf, evidence)
        self.assertTrue(all(item['rects'] for item in data['evidence']))
        self.assertEqual(hashlib.sha256(pdf.read_bytes()).digest(), original_hash)
        self.assertTrue(annotated.startswith(b'%PDF'))
