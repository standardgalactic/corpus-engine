# Aggregation-Induced Representational Drift

Date: 2026-12-11

Status: Exploratory methodological result.

## Population

456 provisionally selected manuscripts.
12,511 full-text chunk embeddings.
768-dimensional Nomic embeddings.

Run identity:

f6d931bbdce6e6a0c40b75b65631934ec9456b5eb92427d2beecd3216776d8f9

Three aggregation operators were evaluated:

- Normalized mean.
- Componentwise maximum followed by normalization.
- Section-balanced normalized mean.

## Pooling sensitivity

Spearman correlations between document characteristics
and within-document cosine agreement:

| Predictor | Mean-Max | Mean-Balanced | Max-Balanced |
|---|---:|---:|---:|
| Substantive words | -0.8922 | -0.5290 | -0.8825 |
| Chunk count | -0.9409 | -0.5912 | -0.9338 |
| Section imbalance | -0.8731 | -0.7800 | -0.8821 |
| Semantic dispersion | -0.8756 | -0.7150 | -0.8816 |

## Neighbourhood preservation

Mean fractional overlap between nearest-neighbour sets:

| Comparison | k=5 | k=10 | k=20 | k=50 |
|---|---:|---:|---:|---:|
| Mean-Max | 0.6171 | 0.6439 | 0.6752 | 0.7289 |
| Mean-Balanced | 0.6430 | 0.6757 | 0.7150 | 0.7855 |
| Max-Balanced | 0.4943 | 0.5377 | 0.5724 | 0.6467 |

## Interpretation

Aggregation operators produce systematically different
document geometries despite operating on identical
underlying chunk embeddings.

Maximum pooling exhibits particularly strong sensitivity
to chunk count. Coordinatewise order statistics provide
a plausible mechanism, since expected coordinate maxima
depend on the number of observations.

Section-balanced pooling exhibits greater sensitivity
to section imbalance, consistent with its deliberate
redistribution of section weights.

These observations motivate the term aggregation-induced
representational drift.

## Limitations

The correlations are exploratory and observational.
Predictors may be strongly interdependent.

Overlapping chunks are not independent observations.
Gaussian coordinate distributions have not been established.

Geometric divergence does not establish semantic degradation,
nor does neighbourhood agreement establish semantic fidelity.

The primary normalized-mean pooling policy remains unchanged.

## Deferred controls

A controlled within-document subsampling experiment should
vary the number of chunk embeddings while holding document
identity fixed.

Additional analyses should distinguish cardinality effects,
section weighting, coordinate dispersion and embedding-space
anisotropy.

These controls are proposed after observing the present
results and must be identified as exploratory follow-up
experiments rather than prespecified confirmatory tests.
