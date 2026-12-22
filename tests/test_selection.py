import unittest

from src.selection import parse_selection, split_sentences


class SelectionTests(unittest.TestCase):
    def test_split_sentences(self):
        self.assertEqual(split_sentences("One. Two words! Three?"), ["One.", "Two words!", "Three?"])

    def test_parse_valid_numbers(self):
        self.assertEqual(parse_selection("2, 3", 4), [2, 3])

    def test_parse_ignores_out_of_range_and_duplicates(self):
        self.assertEqual(parse_selection("1, 9, 1, 0", 3), [1])

    def test_none_and_junk_give_nothing(self):
        self.assertEqual(parse_selection("NONE", 3), [])
        self.assertEqual(parse_selection("I cannot say", 3), [])


if __name__ == "__main__":
    unittest.main()
