import hashlib
import unittest

from extract_documents import extract_document, clean


def parse(source):

    return extract_document(
        source,
        ["synthetic-bibliography-test.tex"],
        hashlib.sha256(
            source.encode("utf-8")
        ).hexdigest(),
        0,
        len(source),
    )


SOURCE = r"""
\documentclass{article}
\title{Bibliography Boundary Regression}
\author{Test Author}

\begin{document}

\maketitle

\begin{abstract}
This manuscript tests the distinction between
formatting declarations and structural boundaries.
\end{abstract}

\section{Introduction}

The introduction establishes the research problem.

\section{Method}

The method establishes the experimental procedure.

\bibliographystyle{plainnat}

Substantive methodological prose continues here.

\section{Conclusion}

The conclusion establishes the principal result.

\bibliography{references}

\end{document}
"""


class BibliographyBoundaryTests(unittest.TestCase):

    def test_early_style_does_not_end_body(self):

        record = parse(SOURCE)

        self.assertIn(
            "Substantive methodological prose continues here.",
            record["body"],
        )

    def test_early_style_does_not_hide_conclusion(self):

        record = parse(SOURCE)

        self.assertIn(
            "The conclusion establishes the principal result.",
            record["conclusion"],
        )

    def test_early_style_does_not_invalidate_manuscript(self):

        record = parse(SOURCE)

        self.assertTrue(
            record["structurally_eligible"],
            record["exclusion_reasons"],
        )

    def test_style_removal_preserves_word_boundary(self):

        self.assertEqual(
            clean(r"Before\bibliographystyle{plainnat}after"),
            "Before after",
        )


if __name__ == "__main__":
    unittest.main()
