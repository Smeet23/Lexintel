import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import pypdfium2 as pdfium
from reportlab.pdfgen.canvas import Canvas

from lexintel.parsing.native_pdf import read_page


class NativePdfTests(unittest.TestCase):
    def test_spans_keep_offsets_and_line_geometry(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "agreement.pdf"
            pdf = Canvas(str(path), pagesize=(400, 400))
            pdf.drawString(40, 330, "7.2 Notice. Either party may terminate")
            pdf.drawString(40, 310, "with 30 days' written notice.")
            pdf.showPage()
            pdf.rect(40, 40, 100, 100)
            pdf.save()
            with pdfium.PdfDocument(path) as document:
                first, second = (read_page(document[index], index + 1, None) for index in range(2))

        self.assertEqual((first.status, second.status), ("text_layer", "no_text_layer"))
        whole = first.span(0, len(first.text.rstrip()))
        self.assertEqual(first.text[whole.start : whole.end], whole.text)
        self.assertEqual(len(whole.rectangles), 2)
        first_line, second_line = whole.rectangles
        self.assertAlmostEqual(first_line[0], 40)
        self.assertGreater(first_line[1], second_line[3])

        offset = first.text.index("30 days")
        phrase = first.span(offset, offset + len("30 days"))
        self.assertEqual(phrase.text, "30 days")
        self.assertEqual(len(phrase.rectangles), 1)
        self.assertGreater(phrase.rectangles[0][0], second_line[0])
        self.assertLess(phrase.rectangles[0][2], second_line[2])


if __name__ == "__main__":
    unittest.main()
