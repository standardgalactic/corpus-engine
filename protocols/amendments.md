# Confirmatory protocol amendments

2026-12-10: Documentation foundation created after the exploratory abstract analysis. The preliminary JSON committed as 67ae7a was discovered to be a per-representation example and replaced with an explicitly marked example. A distinct draft experiment configuration was introduced. No confirmatory inference was run or results inspected by this amendment.

Future amendments must record date, motivation, affected conditions, whether any outcome was previously inspected, and the exact earlier and replacement commit hashes.


## 2026-12-10: Reproducibility and evaluation amendment

Protocol revision: 1.0-draft to 1.1-draft.

Preceding baseline commit:
83aae87731869d13993a09dd89507ad565b25833

Motivation: The initial configuration used nonzero
generation temperature and did not specify stratified
grouped cross-validation or a deterministic fallback
for sparse reference classes.

Changes:

- Temperature zero and explicit generation seed.
- Output hashing and repeatability verification.
- Preservation of the first valid generated output.
- Independent confirmatory regeneration of condition C.
- Stratified grouped nested cross-validation.
- Prespecified fold feasibility and fallback rules.
- Persistent out-of-fold predictions.
- Paired manuscript-family bootstrap evaluation.
- Explicit kappa-based differential selectivity.

The fourteen representation conditions remain unchanged.
The five epistemic stance labels remain distinct.

No confirmatory outcomes were examined in preparing
this amendment. The protocol remains unfrozen.

The replacement revision is identified by the Git
commit containing this amendment.
