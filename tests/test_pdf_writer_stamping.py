import tempfile
import unittest
from pathlib import Path

from pypdf import PdfReader
from reportlab.pdfgen import canvas
from doc_certifier import _stamp_existing_pdf_file, stamp_document


class PdfWriterStampingTest(unittest.TestCase):
    def test_pdf_stamping_preserves_source_pages(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "source.pdf"
            pdf = canvas.Canvas(str(source), pagesize=(612, 792))
            for n in range(2):
                pdf.drawString(50, 700, f"Synthetic source page {n}")
                pdf.showPage()
            pdf.save()
            original = source.read_bytes()
            for stamp in (_stamp_existing_pdf_file, stamp_document):
                with self.subTest(stamp=stamp.__name__):
                    dest = Path(tmp) / (stamp.__name__ + ".pdf")
                    kwargs = dict(cert_id="synthetic-test", authenticity=90, label="REAL")
                    if stamp is stamp_document:
                        kwargs["filename"] = "source.pdf"
                    stamp(str(source), str(dest), **kwargs)
                    result = PdfReader(str(dest))
                    self.assertGreaterEqual(len(result.pages), 2)
                    for n in range(2):
                        page = result.pages[n]
                        self.assertEqual(float(page.mediabox.width), 612)
                        self.assertEqual(float(page.mediabox.height), 792)
                        page_text = page.extract_text()
                        self.assertIn(f"Synthetic source page {n}", page_text)
                        self.assertIn("certified", page_text)
                    self.assertEqual(source.read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
