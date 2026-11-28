from pathlib import Path
import unittest

from maintidoc.pdf import extract_pdf


class TransformerCorpus(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        article = Path(__file__).resolve().parents[1] / "attention is all you need.pdf"
        cls.elements, cls.warnings = extract_pdf(article.read_bytes())

    def test_attention_section(self):
        self.assertTrue(any(item.page == 3 and item.kind == "texte"
                            and "Scaled Dot-Product Attention" in item.text
                            for item in self.elements))

    def test_bleu_table_keeps_empty_cells(self):
        table = next(item.text for item in self.elements
                     if item.page == 8 and item.kind == "tableau"
                     and item.text.startswith("Table 2:"))
        self.assertIn("| EN-DE | EN-FR | EN-DE | EN-FR", table)
        self.assertIn("Transformer (big) | 28.4 | 41.0", table)
        self.assertIn("ByteNet [15] | 23.75 |  |", table)
        self.assertIn("Deep-Att + PosUnk [32] |  | 39.2", table)

    def test_transformer_figure_has_caption_and_crop(self):
        figure = next(item for item in self.elements if item.page == 3
                      and item.kind == "figure" and item.text.startswith("Figure 1:"))
        self.assertTrue(figure.image.startswith(b"\x89PNG\r\n\x1a\n"))


if __name__ == "__main__":
    unittest.main()
