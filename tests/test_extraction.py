import hashlib
import sys
import unittest

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))

from extract_documents import clean, extract_document


def parse(source):

    return extract_document(
        source,
        ["synthetic-test.tex"],
        hashlib.sha256(
            source.encode("utf-8")
        ).hexdigest(),
        0,
        len(source),
    )


class ExtractionRegressionTests(unittest.TestCase):

    def setUp(self):

        path = (
            ROOT
            / "tests"
            / "fixtures"
            / "latex"
            / "empty-conclusion.tex"
        )

        self.source = path.read_text(
            encoding="utf-8"
        )

    def test_empty_conclusion_with_bibliography(self):

        record = parse(self.source)

        self.assertEqual(
            record["conclusion"].strip(),
            "",
        )

        self.assertFalse(
            record["structurally_eligible"]
        )

        self.assertIn(
            "missing_identifiable_conclusion",
            record["exclusion_reasons"],
        )

    def test_substantive_conclusion_preserved(self):

        source = self.source.replace(
            r"\section{Conclusion}",
            r"\section{Conclusion}"
            + "\n\n"
            + "The proposed method preserves "
              "substantive distinctions.\n",
        )

        record = parse(source)

        self.assertEqual(
            record["conclusion"].strip(),
            "The proposed method preserves "
            "substantive distinctions.",
        )

    def test_bibliography_style_removed(self):

        self.assertEqual(
            clean(r"\bibliographystyle{plainnat}"),
            "",
        )

    def test_surrounding_prose_preserved(self):

        self.assertEqual(
            clean(
                r"Before \bibliographystyle{plainnat} after."
            ),
            "Before after.",
        )

    def test_mathematical_content_preserved(self):

        source = (
            r"\begin{equation}"
            r"f(x)=x^2"
            r"\end{equation}"
        )

        result = clean(source)

        self.assertIn("f(x)=x^2", result)

    def test_appendix_after_bibliography(self):

        source = self.source.replace(
            r"\end{document}",
            r"""
\appendix

\section{Supplementary Material}

This is supplementary mathematical material.

\end{document}
""",
        )

        record = parse(source)

        sections = [
            section
            for section in record["sections"]
            if section["heading"]
            == "Supplementary Material"
        ]

        self.assertEqual(len(sections), 1)

        self.assertEqual(
            sections[0]["role"],
            "appendix",
        )


if __name__ == "__main__":
    unittest.main()
