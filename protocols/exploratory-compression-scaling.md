# Exploratory Compression Scaling

Date: December 10, 2026

## Experimental population

456 automatically selected manuscript representatives
from inventory-v4.

Model: granite4.1:3b
Temperature: 0
Seed: 42
Requested summary length: 40–60 words

## Observed results

All 456 abstracts were successfully compressed.
All 456 length-matched extractive controls were
successfully constructed.

Median retained token fraction: 0.422611
Mean retained token fraction: 0.436958

Word-budget compliance:

- Below requested range: 4
- Within requested range: 76
- Above requested range: 376

## Correlation analysis

Source length versus summary length:

- Pearson r: 0.586443
- Spearman rho: 0.616725

Source length versus retained fraction:

- Pearson r: -0.467650
- Spearman rho: -0.462987

## Exploratory scaling regression

Model:

    log(summary_tokens) =
        log(a) + beta * log(source_tokens) + error

Coefficient a: 4.888234
Scaling exponent beta: 0.556210
Conventional 95% CI: [0.489185, 0.623236]
Log-space R-squared: 0.369406

Doubling source length corresponds to a fitted
summary-length multiplier of 1.470402.

## Interpretation

Generated summary length exhibits sublinear scaling
with source length despite a uniform requested
output-length range.

The estimated exponent is compatible with square-root
scaling under the assumed regression model.

Instruction-specified compression budgets must be
distinguished from empirically realized budgets.

## Limitations

This is an exploratory observation, not a
preregistered confirmatory result.

The fitted exponent is specific to the present
corpus, model, prompt, and decoding configuration.

Alternative functional forms have not been compared.
Regression assumptions have not been independently
validated.

The retained-fraction correlation is susceptible
to mathematical coupling through its denominator.

Compression magnitude does not establish semantic
preservation or representational sufficiency.

No universal scaling law is claimed.
