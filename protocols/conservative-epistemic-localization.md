# Conservative Epistemic Localization

Author: Flyxion
Date: December 2026
Status: Completed exploratory experimental phase

## Research question

Can automated evidence localization improve epistemic
reconstruction while reducing representational size,
and can the resulting losses be distinguished from
incorrect determinate assertions?

## Experimental population

The complete provenance benchmark contains 120 synthetic
propositions arranged into 60 contrastive pairs.

The localization experiments use a post hoc selected
population of 40 propositions from the mixed provenance
and hypothetical construction families.

## Principal results

Granite 8B oracle localization:

- Category accuracy: 24/40 to 40/40.
- Elementary agreement: 144/160 to 160/160.
- All 16 original errors recovered.
- No regressions.

Granite 8B word-level lexical localization:

- Exact oracle spans: 20/40.
- Character retention: 37.96%.
- Category accuracy: 40/40.
- Exact elementary vectors: 30/40.
- Elementary agreement: 146/160.
- Conservative vectors: 40/40.
- Original elementary errors corrected: 16.
- New elementary discrepancies: 14.
- Persisting original errors: 0.
- All new discrepancies are absent-to-unspecified
  transitions.

Granite 8B character-level lexical localization:

- Exact oracle spans: 0/40.
- Character retention: 66.93%.
- Category accuracy: 31/40.
- Exact elementary vectors: 25/40.
- Elementary agreement: 144/160.
- Conservative vectors: 31/40.
- Reduced commitment: 7.
- Polarity reversals: 9.

## Information-order evaluation

The elementary property domain consists of present,
absent, and unspecified.

Unspecified is below both determinate values in the
information order. Present and absent are incomparable.

A reconstructed vector is reference-relative conservative
when it is componentwise below the reference vector.

Elementary transitions are classified as:

- Agreement.
- Reduced commitment.
- Increased commitment.
- Polarity reversal.
- Invalid response.

These categories are retained separately rather than
collapsed into a single accuracy measure.

## Full provenance benchmark

Granite 3B:

- Agreement: 290/480.
- Reduced commitment: 98/480.
- Increased commitment: 39/480.
- Polarity reversal: 53/480.
- Conservative vectors: 37/120.

Granite 8B:

- Agreement: 427/480.
- Reduced commitment: 0/480.
- Increased commitment: 25/480.
- Polarity reversal: 28/480.
- Conservative vectors: 77/120.

## Interpretation

Word-level localization transforms the observed error
population from nonconservative assignments into
reductions of epistemic commitment.

Categorical sufficiency, elementary sufficiency, and
textual equivalence are experimentally distinguishable.

Representational reduction can improve reconstruction
by removing competing evidence while simultaneously
removing some locally relevant distinctions.

Reference-relative conservativity is not equivalent to
independently established local evidential warrant.

## Limitations

The benchmark is synthetic and template-dependent.

The localization population was selected after observing
the original failures.

The oracle property references are inherited across
evidence deletion.

Independent local-warrant annotation has not been
performed.

Context length, relevance, and composition are not
independently manipulated.

The comparison of two model sizes does not establish
a general scaling law.

Full-benchmark and selected-population measurements
must not be interpreted as matched comparisons.

## Next phase

Apply the existing reconstruction, localization, and
information-order machinery to natural manuscripts
under progressive disclosure.

Distinguish informational preservation from locally
warranted inference, and preserve proposition identity
across disclosure stages.
