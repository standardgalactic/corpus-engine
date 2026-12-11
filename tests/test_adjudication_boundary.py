import unittest
from unittest.mock import Mock

from corpus_engine.epistemic.adjudication import (
    WarrantAdjudicator,
)


class AdjudicationBoundaryTests(unittest.TestCase):

    def setUp(self):
        # Bypass initialization and model discovery.
        self.adjudicator = object.__new__(
            WarrantAdjudicator
        )

        self.adjudicator.request = Mock(
            side_effect=AssertionError(
                "Inadmissible input reached inference"
            )
        )

        self.passages = [{
            "source_class": "authorial",
            "section": "body",
            "text": "The experiment remains unverified.",
        }]

    def test_empty_proposition_all_dimensions(self):

        claim = {
            "proposition": "",
            "stance": "indeterminate",
            "epistemic_status": "empirical_result",
        }

        for dimension in (
            "content",
            "stance",
            "warrant",
        ):
            with self.subTest(dimension=dimension):

                result = self.adjudicator.adjudicate(
                    claim,
                    self.passages,
                    dimension,
                )

                self.assertEqual(
                    result["status"],
                    "inadmissible_claim",
                )

                self.assertIsNone(
                    result["judgement"]
                )

        self.adjudicator.request.assert_not_called()

    def test_missing_evidence_is_distinct(self):

        claim = {
            "proposition": "The mechanism remains untested.",
            "stance": "endorses",
            "epistemic_status": "hypothesis",
        }

        result = self.adjudicator.adjudicate(
            claim,
            [],
            "warrant",
        )

        self.assertEqual(
            result["status"],
            "no_evidence_supplied",
        )

        self.assertIsNone(result["judgement"])

        self.adjudicator.request.assert_not_called()


if __name__ == "__main__":
    unittest.main()
