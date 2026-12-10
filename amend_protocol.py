#!/usr/bin/env python3

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent

config_path = ROOT / "configurations/representational-sufficiency-v1.json"
protocol_path = ROOT / "protocols/experimental-design.md"
amendments_path = ROOT / "protocols/amendments.md"

config = json.loads(config_path.read_text(encoding="utf-8"))
protocol = protocol_path.read_text(encoding="utf-8")
amendments = amendments_path.read_text(encoding="utf-8")

if config["protocol_version"] != "1.0-draft":
    raise RuntimeError("Unexpected protocol version")

# Verify the previously established experimental conditions.

assert len(config["representations"]) == 14
assert "I2" in config["representations"]
assert "J1" in config["representations"]
assert "J2" in config["representations"]

assert config["annotation"]["determinate_primary_labels"] == [
    "endorses",
    "examines",
    "refutes",
]

# Update protocol revision without claiming it is frozen.

config["protocol_version"] = "1.1-draft"

# Generation reproducibility.

generation = config["generation"]

generation["decoding"]["temperature"] = 0.0
generation["decoding"]["seed"] = 42

generation["reproducibility"] = {
    "require_exact_model_digest": True,
    "require_exact_prompt_hash": True,
    "require_output_sha256": True,
    "require_backend_version": True,
    "require_hardware_metadata": True,
    "verify_repeatability": True,
    "verification_repetitions": 3,
    "verification_sample_size": 10,
    "verification_seed": 42,
    "assume_temperature_zero_is_deterministic": False,
    "preserve_first_valid_output": True,
    "overwrite_existing_output": False,
    "record_repeatability_failures": True,
    "regenerate_exploratory_summaries_for_confirmatory_C": True,
}

# Stratified, grouped nested cross-validation.

probes = config["probes"]

probes["cross_validation"] = {
    "splitter": "StratifiedGroupKFold",
    "shuffle": True,
    "random_state": 42,
    "group_variable": "manuscript_family",
    "stratification_variable": "task_reference_label",
    "shared_splits_across_representations": True,
    "persist_fold_assignments": True,
    "require_all_classes_in_training_folds": True,
    "require_all_classes_in_validation_folds": True,
    "require_all_classes_in_test_folds": True,
    "outer_fold_candidates": [5, 4, 3],
    "inner_fold_candidates": [3, 2],
    "fallback_selection": (
        "Choose the first feasible outer and inner "
        "fold combination in descending order, "
        "using reference labels and family identifiers "
        "only, before fitting any model."
    ),
    "if_no_feasible_partition": "report_unevaluable",
    "allow_posthoc_label_collapsing": False,
}

probes["feasibility_fallback"] = (
    "Use the largest prespecified feasible fold "
    "configuration; otherwise report unevaluable."
)

probes["prediction_storage"] = {
    "store_out_of_fold_predictions": True,
    "store_reference_labels": True,
    "store_document_ids": True,
    "store_family_ids": True,
    "store_fold_ids": True,
    "store_selected_hyperparameters": True,
    "store_class_probabilities": True,
}

# Paired uncertainty estimation.

config["metrics"]["bootstrap"] = {
    "replicates": 10000,
    "confidence_level": 0.95,
    "seed": 42,
    "unit": "manuscript_family",
    "paired_across_representations": True,
    "input": "fixed_out_of_fold_predictions",
    "interval_method": "percentile",
    "resample_predictions_without_refitting": True,
    "undefined_metric_policy": "record_and_report",
    "interpretation": (
        "Conditional uncertainty for the observed "
        "out-of-fold predictions, not full uncertainty "
        "over alternative training datasets."
    ),
}

config["metrics"]["differential_selectivity"] = {
    "baseline": "B",
    "metric": "cohen_kappa",
    "formula": (
        "(kappa_stance_R - kappa_stance_B) - "
        "(kappa_topic_R - kappa_topic_B)"
    ),
    "require_common_evaluation_population": True,
    "report_constituent_gains": True,
}

# Resolve the CV specification blocker while retaining
# the empirical feasibility and remaining design blockers.

config["freeze_blockers"] = [
    blocker
    for blocker in config["freeze_blockers"]
    if blocker != "prespecify_CV_fallback_and_primary_contrasts"
]

for blocker in [
    "verify_generation_repeatability",
    "verify_grouped_stratified_fold_feasibility",
    "freeze_primary_contrasts",
    "freeze_clustering_resolutions",
    "verify_independent_annotation_availability",
]:
    if blocker not in config["freeze_blockers"]:
        config["freeze_blockers"].append(blocker)

# Amend the human-readable protocol.

protocol = protocol.replace(
    "**Version:** 1.0 draft",
    "**Version:** 1.1 draft",
    1,
)

generation_section = """
### Generation reproducibility

The confirmatory generator uses Granite 4.1 3B with
temperature zero and an explicit seed of 42, subject to
verification of backend support. Exact model digests,
prompt hashes, decoding settings, backend versions and
hardware metadata are recorded.

Temperature zero is not assumed to guarantee identical
outputs. Repeatability is assessed on ten eligible
development manuscripts outside the confirmatory sample,
selected using seed 42. Each applicable generation
procedure is executed three times, and the resulting
output hashes are compared.

Any repeatability failure is recorded. If exact
repeatability cannot be established, generation is
treated as a recorded computational observation rather
than a guaranteed deterministic transformation. The
first valid output is retained without outcome-dependent
selection or replacement.

All confirmatory outputs are preserved with SHA-256
hashes. Condition C is generated anew under the frozen
confirmatory configuration. Existing exploratory
summaries remain unchanged and are not silently
substituted for confirmatory representations.

"""

cv_section = """
### Stratified grouped cross-validation

The primary computational evaluation uses nested
StratifiedGroupKFold cross-validation with manuscript
family as the grouping variable and the reference label
for the relevant classification task as the
stratification variable.

The initial configuration is five outer folds and
three inner folds, with shuffling enabled and random
state 42. Identical fold assignments are used across
representation conditions within each task.

Feasibility is established using reference labels and
family identifiers before any model is fitted.
Every training, validation and test partition must
contain all classes required by the corresponding
analysis, and no manuscript family may cross a
training-evaluation boundary.

If the initial configuration is infeasible, candidate
outer-fold counts are considered in the order five,
four and three, with inner-fold counts considered in
the order three and two. The first combination for
which every outer and inner partition satisfies the
requirements is selected and recorded.

If no admissible combination exists, that analysis is
reported as unevaluable under the prespecified
protocol. Labels must not be collapsed or redefined
in response to observed model performance.

The primary stance analysis retains the three
determinate reference classes. Mixed and Indeterminate
remain distinct in the secondary five-class analysis.

Fold assignments, out-of-fold predictions, reference
labels, manuscript identifiers, family identifiers,
class probabilities and selected hyperparameters are
preserved for subsequent evaluation.

"""

bootstrap_section = """
### Paired uncertainty estimation

Representation comparisons use paired bootstrap
resampling of manuscript families, based on stored
out-of-fold predictions from identical evaluation
partitions. Each bootstrap replicate uses the same
sampled families across the compared representations.

The primary uncertainty procedure uses 10,000
replicates, seed 42 and 95 percent percentile
confidence intervals. Undefined metric values and
the number of valid replicates are reported.

These intervals quantify uncertainty conditional on
the fitted cross-validation predictions. They do not
fully capture variation arising from alternative
training samples, model fitting or fold assignments.

Differential selectivity is calculated on a common
evaluation population as:

    Delta(R) = [kappa_stance(R) - kappa_stance(B)]
             - [kappa_topic(R) - kappa_topic(B)]

Both constituent gains are reported separately.
The statistic is interpreted as a differential
chance-corrected performance change, not as proof
that the two classification tasks have identical
difficulty.

"""

insertions = [
    ("## Target proposition and annotation", generation_section),
    ("## Primary and secondary contrasts", cv_section),
    ("## Provenance and reporting", bootstrap_section),
]

for heading, section in insertions:
    if protocol.count(heading) != 1:
        raise RuntimeError(f"Unexpected heading: {heading}")

    protocol = protocol.replace(
        heading,
        section.strip() + "\n\n" + heading,
        1,
    )

# Record the amendment.

amendments += """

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
"""

# Write only after all transformations and checks succeed.

config_path.write_text(
    json.dumps(config, indent=2, ensure_ascii=False) + "\n",
    encoding="utf-8",
)

protocol_path.write_text(protocol, encoding="utf-8")
amendments_path.write_text(amendments, encoding="utf-8")

print("Protocol amended to version 1.1-draft")
print("Representation conditions:", len(config["representations"]))
print("Generation temperature:", generation["decoding"]["temperature"])
print("Generation seed:", generation["decoding"]["seed"])
print("Cross-validation:", probes["cross_validation"]["splitter"])
print("Remaining freeze blockers:")

for blocker in config["freeze_blockers"]:
    print("  -", blocker)
