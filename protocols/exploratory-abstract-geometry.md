# Source–Referent Agreement Reversal

Date: 2026-12-11

Status: Exploratory empirical result.

## Population

456 provisionally consolidated manuscript families
from a single-author, intellectually interconnected corpus.

All four representation conditions have complete coverage.

B: Authorial abstract.
C: Generative compression of the abstract.
D: Granite-token-length-matched prefix extraction.
L: Normalized-mean full-text embedding.

## Individual geometric agreement

| Comparison | Mean cosine |
|---|---:|
| B:C | 0.950988 |
| B:D | 0.955511 |
| B:L | 0.926606 |
| C:D | 0.924371 |
| C:L | 0.905061 |
| D:L | 0.894883 |

Paired generative advantage:

Source agreement: -0.004522.
Full-text agreement: +0.010179.

Generation exhibits greater source agreement in 36.84%
of manuscripts and greater full-text agreement in 66.89%.

## Joint outcomes

| Outcome | Manuscripts |
|---|---:|
| Generation better on both criteria | 132 |
| Generation better on source only | 36 |
| Generation better on full text only | 173 |
| Extraction better on both criteria | 115 |
| Ties on either criterion | 0 |

The two evaluation criteria disagree for 209 manuscripts,
or approximately 45.83% of the population.

## Global relational geometry

Spearman correlations over 103,740 interdocument pairs:

| Reference | Generation | Extraction |
|---|---:|---:|
| Authorial abstract | 0.856415 | 0.868916 |
| Full manuscript | 0.694204 | 0.661976 |

## Local neighbourhood geometry

| Comparison | k=5 | k=10 | k=20 | k=50 |
|---|---:|---:|---:|---:|
| B:C | 0.5070 | 0.5594 | 0.6020 | 0.6748 |
| B:D | 0.5373 | 0.5605 | 0.6014 | 0.6753 |
| B:L | 0.3956 | 0.4419 | 0.4969 | 0.5913 |
| C:L | 0.3276 | 0.3634 | 0.4175 | 0.5207 |
| D:L | 0.3066 | 0.3502 | 0.3941 | 0.4954 |

## Geometric degradation

Relative to the authorial abstract, mean full-text
cosine agreement decreases by:

Generation: 0.021545.
Extraction: 0.031723.

Generation reduces this measured degradation by
approximately 32.1% relative to prefix extraction.

This is not an estimate of semantic information recovery.

## Interpretation

The transformation that better preserves the geometry
of an immediate source need not better approximate
the geometry of the larger object represented by
that source.

This phenomenon is provisionally termed
source–referent agreement reversal.

The reversal is observed in individual cosine agreement
and global relational geometry. Full-text neighbourhood
agreement also consistently favours generation.

## Dispersion-associated representational difficulty

Spearman correlations between full-text chunk dispersion
and full-text cosine agreement:

Authorial abstract: -0.764009.
Generative compression: -0.726814.
Extractive compression: -0.688328.

Correlation between dispersion and relative generative
advantage: +0.037220.

These associations motivate further investigation of
document heterogeneity and representational difficulty.

## Limitations

The corpus is not a random sample of independent texts.
Intellectual, historical, stylistic and mathematical
dependencies may extend across manuscript families.

Bootstrap intervals are exploratory resampling summaries,
not calibrated uncertainty estimates for a general
scientific population.

Full-text embeddings are geometric references rather
than independently validated semantic ground truth.

Dispersion and full-text agreement share underlying
embedding data and may exhibit mathematical coupling.

The extractive baseline is prefix extraction, not
optimized extractive summarization.

Length matching is exact under the Granite tokenizer
but not under the Nomic tokenizer.

These results do not establish factual fidelity,
preservation of epistemic stance, information recovery,
or universal superiority of generative compression.

## Deferred controls

Compare alternative extractive selection policies.
Repeat the analysis under alternative full-text pooling.
Investigate document-length and dispersion confounding.
Evaluate research-programme and chronological dependence.
Replicate on independently authored external corpora.
Evaluate semantic and epistemic preservation separately.
