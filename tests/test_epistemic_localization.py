import unittest

from corpus_engine.epistemic.localization import (
    sentence_spans,
    candidate_windows,
    localize,
    span_overlap,
)


class LocalizationTests(unittest.TestCase):

    def test_sentence_offsets(self):

        text = "First sentence. Second sentence."

        spans = sentence_spans(text)

        self.assertEqual(
            [text[a:b] for a, b in spans],
            ["First sentence.", "Second sentence."],
        )

    def test_window_offsets(self):

        text = "First sentence. Second sentence."

        candidates = candidate_windows(text)

        self.assertEqual(len(candidates), 3)

        for candidate in candidates:

            self.assertEqual(
                text[
                    candidate["char_start"]:
                    candidate["char_end"]
                ],
                candidate["text"],
            )

    def test_lexical_selection(self):

        text = (
            "The temperature increased. "
            "The voltage decreased."
        )

        for method in ("word", "character"):

            result = localize(
                "The voltage decreased.",
                text,
                method=method,
            )

            self.assertEqual(
                result["selected"]["text"],
                "The voltage decreased.",
            )

    def test_exact_overlap(self):

        span = {
            "char_start": 10,
            "char_end": 20,
        }

        result = span_overlap(span, span)

        self.assertTrue(result["exact"])
        self.assertEqual(result["f1"], 1.0)

    def test_partial_overlap(self):

        selected = {
            "char_start": 0,
            "char_end": 20,
        }

        reference = {
            "char_start": 10,
            "char_end": 30,
        }

        result = span_overlap(
            selected,
            reference,
        )

        self.assertEqual(
            result["precision"], 0.5
        )

        self.assertEqual(
            result["recall"], 0.5
        )

        self.assertEqual(
            result["f1"], 0.5
        )

    def test_no_overlap(self):

        result = span_overlap(
            {"char_start": 0, "char_end": 10},
            {"char_start": 20, "char_end": 30},
        )

        self.assertEqual(result["f1"], 0.0)

    def test_empty_evidence(self):

        result = localize("A proposition.", "")

        self.assertIsNone(result["selected"])


if __name__ == "__main__":
    unittest.main()
