# Schema-Conditioned Epistemic Sparsification

Author: Flyxion
Date: December 2026
Status: Exploratory

## Experimental population

The experiment uses 380 claim instances extracted from
ten manuscripts under progressive textual disclosure.

The duplicated initial assessments are excluded.

Both attribution configurations use the same claims,
candidate passages, retrieval procedure, model,
temperature, and seed.

## Intervention

The original output schema requires an attribution array
and a redundant aggregate assessment field.

The revised schema removes the aggregate field and
computes selection status deterministically.

The associated prompt instructions are also revised.

Consequently, the intervention combines schema and
prompt modifications.

## Structural validity

Original configuration: 139/380 valid responses.
Revised configuration: 380/380 valid responses.

All 241 original validation failures arise from
inconsistency between nonempty attribution arrays
and the aggregate assessment field.

## Selection transitions

Original nonempty selections: 241.
Revised nonempty selections: 48.

Selection withdrawn: 193.
Empty in both: 139.
Selected in both: 48.
Selection introduced: 0.

The revised selection domain is a strict subset
of the original selection domain.

## Passage-level results

Original attributions: 961.
Revised attributions: 180.
Common attributions: 167.
Withdrawn attributions: 794.
Introduced attributions: 13.

Mean Jaccard similarity over claims with at least
one nonempty selection: 0.164123.

Mean Jaccard similarity when both configurations
select passages: 0.824033.

Revised passage set is a subset of the original
for 36 of the 48 jointly nonempty claims.

Relationship agreement on shared passages:
0.976048 (163/167).

## Interpretation

The intervention produces substantial sparsification
of expressed evidential relationships while preserving
much of the relational structure conditional on
continued selection.

Structural validity and expressional completeness
are distinct properties of a generative system.

The results motivate a distinction between conditional
semantic stability and expressional stability.

## Limitations

The original and revised prompts differ as well as
their output schemas.

No independent semantic adjudication has established
whether withdrawn attributions were correct.

High conditional agreement does not establish accuracy.

The manuscripts constitute a small, intellectually
interdependent, single-author corpus.

The results do not establish generalization across
models, corpora, decoding mechanisms, or prompts.

## Next experiment

Evaluate proposition-passage relationships using
elementary classification operations that require
an explicit decision for every candidate passage.

Include positive, negative, contradictory, and
qualification controls.

Compare the resulting evidence classifications
against both existing attribution configurations.
