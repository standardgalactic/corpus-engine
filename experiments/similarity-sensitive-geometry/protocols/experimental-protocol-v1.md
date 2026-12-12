# Similarity-Sensitive Corpus Geometry

Author: Flyxion
Date: December 12, 2026
Status: Initial protocol, prior to experimental execution

## 1. Research objective

Investigate whether similarity-sensitive measures of corpus
diversity can suppress artificial multiplicity while preserving
substantive differentiation between intellectual objects.

The objective is not to minimize the influence of any particular
research programme or generative production batch.

## 2. Experimental population

The primary population comprises 1,414 eligible manuscripts
from the comprehensive corpus geometry experiment.

The original embedding matrices and corrected metadata indices
will remain unchanged.

All exclusions, population selections and transformations must
be explicitly recorded.

## 3. Representation conditions

R1: Original normalized-mean manuscript embeddings.

R2: Globally centred and subsequently normalized embeddings.

R3: Globally centred embeddings projected onto the first
200 principal components and subsequently normalized.

These conditions represent alternative measurement geometries.
None is presumed to constitute semantic ground truth.

## 4. Similarity diagnostics

For each representation condition, calculate:

- Pairwise cosine similarity distribution.
- Nearest-neighbour similarity distribution.
- Quantiles of nearest-neighbour distance.
- Exact and approximate geometric duplication counts.
- Threshold neighbourhood-size distributions.
- Global resultant length.

Use cosine thresholds:

0.85, 0.90, 0.925, 0.95, 0.975, 0.99.

These thresholds are experimental parameters, not established
boundaries of semantic equivalence.

## 5. Similarity kernel

For normalized manuscript vectors x_i and x_j, define:

d_ij = 1 - cosine(x_i, x_j)

Z_ij(h) = exp(-d_ij / h)

Evaluate 31 logarithmically spaced bandwidths between
0.0001 and 10, inclusive.

The bandwidth grid must not be retrospectively selected to
produce a preferred historical interpretation.

## 6. Similarity-sensitive diversity

Evaluate Leinster-Cobbold diversity at orders:

q = 0, 1, 2, infinity.

Use uniform manuscript probabilities as the primary baseline.

Distinguish similarity-sensitive diversity from categorical
entropy, manuscript count and effective sample size.

## 7. Magnitude and optimized diversity

Investigate magnitude through the linear system:

Z w = 1

Record numerical rank, conditioning, residuals, negative
weights and sensitivity to regularization.

Evaluate ridge parameters:

1e-10, 1e-8, 1e-6, 1e-4.

Signed magnitude weights must not be silently interpreted as
probabilities or clipped without identifying the resulting
procedure as a different estimator.

Separately investigate nonnegative minimum-energy probability
distributions on the simplex.

## 8. Controlled duplication

Introduce exact copies at multiplicities:

1, 2, 5, 10, 20, 50, 100.

Compare manuscript count, categorical diversity,
similarity-sensitive diversity, magnitude, optimized
diversity and inverse-neighbourhood weighting.

Test both isolated duplication and duplication within
densely populated geometric neighbourhoods.

## 9. Distinctness preservation

Construct controlled interventions that introduce distinguishable
objects at multiple geometric distances from existing objects.

Evaluate whether redundancy-adjustment procedures preserve
the contribution of these objects.

Include nontransitive similarity configurations in which
A resembles B and B resembles C, but A and C are less similar.

## 10. Historical application

Only after controlled evaluation should the methods be applied
to chronological corpus analysis.

The August 29 generative production batch constitutes an
observational case, not an optimization target.

Exact project membership must be established independently
of geometric similarity.

## 11. Interpretation

Geometric redundancy is representation-dependent.

Neither high similarity nor low marginal geometric contribution
establishes argumentative equivalence, lack of originality,
absence of authorship or lack of intellectual value.

Independent semantic validation remains necessary.

## 12. Reproducibility

Preserve input hashes, population identifiers, transformation
parameters, numerical tolerances, random seeds, software
versions and complete experimental outputs.

Use deterministic seeds:

42, 137, 271, 577, 997.

Distinguish protocol amendments from the original protocol.
