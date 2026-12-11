import unittest

from corpus_engine.epistemic.validation import (
    validate_claim,
)


class ClaimAdmissibilityTests(unittest.TestCase):

    def claim(self, proposition):
        return {
            "proposition": proposition,
            "stance": "endorses",
            "epistemic_status": "hypothesis",
        }

    def test_empty(self):
        self.assertFalse(
            validate_claim(self.claim(""))["admissible"]
        )

    def test_whitespace(self):
        self.assertFalse(
            validate_claim(self.claim(" \n\t"))["admissible"]
        )

    def test_missing(self):
        self.assertFalse(
            validate_claim({})["admissible"]
        )

    def test_null(self):
        self.assertFalse(
            validate_claim(self.claim(None))["admissible"]
        )

    def test_punctuation_only(self):
        self.assertFalse(
            validate_claim(self.claim("..."))["admissible"]
        )

    def test_valid(self):
        self.assertTrue(
            validate_claim(
                self.claim("The hypothesis remains untested.")
            )["admissible"]
        )

    def test_indeterminate_is_permitted(self):
        claim = self.claim("The mechanism remains uncertain.")
        claim["stance"] = "indeterminate"
        claim["epistemic_status"] = "indeterminate"

        self.assertTrue(
            validate_claim(claim)["admissible"]
        )


if __name__ == "__main__":
    unittest.main()
