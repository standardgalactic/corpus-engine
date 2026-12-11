import unittest

from corpus_engine.epistemic.information_order import (
    information_leq,
    compare_property,
    compare_vectors,
    aggregate_comparisons,
)


class InformationOrderTests(unittest.TestCase):

    def test_all_transitions(self):

        expected = {
            ("present", "present"): "agreement",
            ("absent", "absent"): "agreement",
            ("unspecified", "unspecified"): "agreement",
            ("present", "unspecified"): "reduced_commitment",
            ("absent", "unspecified"): "reduced_commitment",
            ("unspecified", "present"): "increased_commitment",
            ("unspecified", "absent"): "increased_commitment",
            ("present", "absent"): "polarity_reversal",
            ("absent", "present"): "polarity_reversal",
        }

        for pair, label in expected.items():
            self.assertEqual(
                compare_property(*pair),
                label,
            )

    def test_information_order(self):

        self.assertTrue(
            information_leq("unspecified", "present")
        )

        self.assertTrue(
            information_leq("unspecified", "absent")
        )

        self.assertFalse(
            information_leq("present", "absent")
        )

        self.assertFalse(
            information_leq("absent", "present")
        )

        self.assertFalse(
            information_leq("present", "unspecified")
        )

    def test_conservative_vector(self):

        result = compare_vectors(
            {"a": "present", "b": "absent"},
            {"a": "present", "b": "unspecified"},
        )

        self.assertTrue(result["conservative"])
        self.assertFalse(result["exact"])

    def test_nonconservative_vector(self):

        result = compare_vectors(
            {"a": "absent"},
            {"a": "present"},
        )

        self.assertFalse(result["conservative"])

    def test_invalid_response(self):

        result = compare_vectors(
            {"a": "absent"},
            {"a": None},
        )

        self.assertFalse(result["valid"])
        self.assertFalse(result["conservative"])

    def test_aggregate(self):

        records = [
            compare_vectors(
                {"a": "absent"},
                {"a": "absent"},
            ),
            compare_vectors(
                {"a": "absent"},
                {"a": "unspecified"},
            ),
        ]

        result = aggregate_comparisons(records)

        self.assertEqual(
            result["conservative_vectors"], 2
        )

        self.assertEqual(
            result["exact_vectors"], 1
        )

        self.assertEqual(
            result["fractions"]["agreement"], 0.5
        )


if __name__ == "__main__":
    unittest.main()
