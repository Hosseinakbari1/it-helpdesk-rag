import tempfile
import unittest
from pathlib import Path

from src.loader import load_chunks
from src.retriever import BM25Retriever, tokenize

DOCS = Path(__file__).resolve().parent.parent / "docs"


class LoaderTests(unittest.TestCase):
    def test_splits_paragraphs_and_keeps_source(self):
        with tempfile.TemporaryDirectory() as d:
            Path(d, "a.txt").write_text("one\nline\n\n\n\ntwo\n", encoding="utf-8")
            got = [(c.source, c.index, c.text) for c in load_chunks(d)]
        self.assertEqual(got, [("a.txt", 0, "one line"), ("a.txt", 1, "two")])

    def test_empty_folder_is_an_error(self):
        with tempfile.TemporaryDirectory() as d, self.assertRaises(ValueError):
            load_chunks(d)


class RetrieverTests(unittest.TestCase):
    def setUp(self):
        self.retriever = BM25Retriever(load_chunks(DOCS))

    def test_finds_the_right_document(self):
        for question, source in [("reset password", "password.txt"), ("VPN fails", "vpn.txt")]:
            with self.subTest(question):
                self.assertEqual(self.retriever.search(question)[0][0].source, source)

    def test_no_shared_words_returns_nothing(self):
        self.assertEqual(self.retriever.search("cafeteria menu"), [])
        self.assertEqual(self.retriever.search(""), [])

    def test_top_k_and_order(self):
        scores = [s for _, s in self.retriever.search("helpdesk account sign", top_k=2)]
        self.assertEqual(len(scores), 2)
        self.assertGreaterEqual(scores[0], scores[1])

    def test_wifi_spellings_match(self):
        self.assertEqual(tokenize("Wi-Fi"), tokenize("wifi"))


if __name__ == "__main__":
    unittest.main()
