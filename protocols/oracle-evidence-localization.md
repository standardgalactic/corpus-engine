# Oracle Evidence Localization

Author: Flyxion
Date: December 2026
Status: Exploratory mechanism experiment

## Objective

Determine whether proposition-conditioned epistemic
reconstruction improves when competing evidence-producing
events are removed without introducing new documentary
content or modifying the classifier.

## Conditions

O1: Original heterogeneous evidence.

O2: Oracle-selected, target-specific verbatim evidence.

O3: Verbatim evidence concerning the competing proposition.

The experiment uses 40 target propositions from the mixed
provenance and hypothetical construction families of the
proposition-conditioned provenance benchmark.

## Run identifiers

Original Granite 3B:
e9b9689af9f30a14

Original Granite 8B:
70518601f7cc8245

Localization Granite 3B:
00f4fb4aafb54810

Localization Granite 8B:
46fa72569a908e4b

## Results

| Measurement | Granite 3B | Granite 8B |
|---|---:|---:|
| O1 category accuracy | 10/40 | 24/40 |
| O2 category accuracy | 20/40 | 40/40 |
| O1 elementary accuracy | 89/160 | 144/160 |
| O2 elementary accuracy | 110/160 | 160/160 |
| O2 exact property vectors | 0/40 | 40/40 |
| Corrected categories | 10 | 16 |
| Regressed categories | 0 | 0 |
| O3 unresolved categories | 40/40 | 40/40 |
| Valid elementary responses | 320/320 | 320/320 |

## Interpretation

Oracle localization recovers all observed category and
elementary property errors for Granite 8B in the selected
population.

Granite 3B exhibits partial recovery but retains substantial
elementary reconstruction limitations.

Both models withhold determinate classifications when
supplied exclusively with competing evidence.

The results are consistent with contextual epistemic
interference: the coexistence of relevant and competing
evidence can impair reconstruction of properties associated
with a particular proposition.

The experiment demonstrates nonmonotonic operational
sufficiency under controlled documentary deletion.

## Limitations

The evidence families were selected after observing
failures in the original benchmark.

The cases are synthetic and template-dependent.

Localization is oracle-assisted rather than automated.

Inherited elementary property references may not remain
fully justified after evidence removal.

Evidence deletion changes context length, composition,
and relevance simultaneously.

O3 categorical withholding does not establish that all
elementary property assignments are correct.

The results do not independently identify an internal
causal mechanism or establish generalization to natural
manuscripts.

## Next experiment

Compare automated proposition-conditioned evidence
localization against the original heterogeneous condition
and the oracle localization condition.

Preserve source spans and localization provenance.
Evaluate localization accuracy separately from downstream
epistemic reconstruction accuracy.
