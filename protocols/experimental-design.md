# Representational Sufficiency: Experimental Design

**Author:** Flyxion  
**Version:** 1.0 draft  
**Status:** Proposed confirmatory protocol, **not yet frozen or preregistered**.  
**Exploratory baseline:** Existing abstract summaries, embeddings, and clusters in the repository remain exploratory. They generated hypotheses and must not be represented as confirmatory observations.

## Question and inferential limits

Under what transformations do intellectual distinctions become operationally unrecoverable, and how does recoverability depend on length, source selection, generative transformation, embedding, pooling, and probe? A probe failure demonstrates failure under a specified probe, not loss of information. Human failure is evidence of textual insufficiency, not by itself proof of information-theoretic loss.

## Population and eligibility

The catalogue contains 1,026 abstract-bearing records and 3,878 distinct LaTeX file contents; these are not interchangeable counts of independent manuscripts. The prospective sampling frame consists of manuscript families with an author-written abstract, recoverable full text, and identifiable introduction and conclusion. Revisions are grouped before sampling. Record every exclusion reason and the resulting eligible-family count. Deliberately select 150–200 eligible manuscript families with similar terminology serving different intellectual purposes; the sample is purposive and estimates do not generalize automatically to the entire corpus. Select and register the sample before confirmatory embedding and outcome examination.

## Transformations

Let `D_i` be full text, `A_i` author abstract, `q_i` the prospectively annotated target proposition, `G` the frozen Granite generator, `E` the frozen Nomic embedding model, and `P` the fitted classifier. The primary outcome is a stagewise recoverability profile. Each textual condition is embedded identically under a registered input prefix and tokenizer.

| Condition | Content |
| --- | --- |
| A | Title |
| B | Author-written abstract |
| C | Fixed Granite abstract summary |
| D | Extract from abstract matched in tokens to C |
| E | Start of introduction matched in tokens to B |
| F | End of conclusion matched in tokens to B |
| G | Abstract plus introduction |
| H | Abstract plus introduction plus conclusion |
| I | Introduction-guided Granite extended summary of full text, 400–600 words |
| I2 | Granite full-text summary without introduction guidance, token-matched to I |
| J1 | Random body passage token-matched to B, using five fixed seeds |
| J2 | Random body passage token-matched to I, using five fixed seeds |
| K | Extended summary I truncated to B's token length |
| L | Normalized mean of L2-normalized, overlapping full-text chunk embeddings |

Token lengths use the **embedding model's tokenizer**, whose exact implementation must be verified. Chunking for L is provisionally 512 tokens with overlap 64; confirm this against the usable context after the input prefix/proposition. Truncate texts exceeding context only at sentence boundaries and report instances and tokens lost; truncation is a potential confound. Componentwise maximum and section-balanced averaging are sensitivity analyses, not primary pooling. I is TSTR-inspired, not a reproduction of TSTR.

The primary generator is provisionally `granite4.1:3b`; do not claim that exploratory cached summaries satisfy confirmatory provenance until the exact digest, prompt bytes/hash and inference settings are verified. The 8B model, if used, is a separate, labelled sensitivity analysis.

## Target proposition and annotation

Write one target proposition per selected manuscript before evaluation; identify the supporting full-text passages and source positions. Stance: **endorses** (advances/defends), **examines** (investigates without accepting), **refutes** (rejects/argues against), **mixed** (conditional or conflicting positions), **indeterminate** (evidence insufficient). Preserve the five-way distinction. Use a fixed topic/method codebook. Independently double-annotate a random 25% of full-text reference records and report Cohen's kappa, raw disagreement and adjudication. Representation-level annotators must differ from the manuscript's reference annotator, view only the representation and fixed proposition, and be blinded to the reference label. Randomize viewing order. Report indeterminate transitions separately from polarity reversals, attenuation and loss of conditionality.

## Computational probes

Use grouped, nested cross-validation by manuscript family with no revisions shared across training and evaluation folds. Primary stance score uses only determinate reference labels (endorses, examines, refutes); full five-class results are secondary, retaining mixed and indeterminate separately. The stance probe receives `E(q_i + fixed_delimiter + R_i)`; topic and method probes receive `E(R_i)`. Include `E(q_i)` as a proposition-only leakage control. For full-text embeddings, append the same proposition to each chunk, account for its token cost and record the resulting aggregation. Fix the logistic regression implementation, hyperparameter grid, folds and fallback for sparse classes before evaluating outcomes.

## Primary and secondary contrasts

C versus D tests generative versus extractive abstract compression. E versus J1 and F versus J1 test section selection at matched length. I versus I2 tests guidance at matched summary length. I versus J2 tests generated selection against random passage content (not a pure source-only contrast). J2 versus J1 tests length within random body sampling. B versus C and B versus K are pipeline-level comparisons, not single-factor causal controls. H versus G and L versus H are additional source/aggregation comparisons. Specify which comparisons form the confirmatory primary family, the effect direction and Holm adjustment **before results inspection**.

## Metrics

Evaluate macro-F1 and Cohen's kappa for stance, topic, and method with class supports; report confusion/transition matrices and representation-level human recoverability. Estimate paired differences and 95% grouped bootstrap confidence intervals (10,000 replicates) at manuscript-family level. Differential selectivity relative to abstract B is the kappa stance gain minus kappa topic gain; report both constituent gains. For the same manuscript universe, compute neighbour overlap with L at k=5,10,20,50, divided by k. L is a reference **not semantic ground truth**. Report adjusted Rand index and adjusted mutual information for partitions, five-seed cluster stability, fixed-vocabulary terminology recall, token expenditure and inference time, along with failures and omissions. Ensure clustering resolutions, partition matching and seed policy are prespecified.

## Provenance and reporting

Keep experimental configuration separate from per-document/per-condition representation records. The fixed configuration resides at `configurations/representational-sufficiency-v1.json`; examples of representation records reside in `schemas/`. Generated records go into a confirmatory-specific versioned directory, never into existing exploratory caches. Store document and family IDs, source hashes, representation ancestry, exact prompt/model/tokenizer identification, token lengths, chunk/pooling/truncation methods and timing. Preserve every deviation in a dated amendment log. Report all prespecified conditions regardless of whether they support the hypotheses.

## Freeze requirements

This document is **not yet a completed preregistration**. Before any confirmatory analysis, complete the LaTeX section parser and eligibility audit, construct manuscript families and the selection log, write and freeze the topic/method codebook and annotation procedure, record exact model and tokenizer digests, freeze prompts and seeds, verify context handling, predefine the sparse-class cross-validation fallback and primary contrast family, and record a versioned protocol hash. The pre-existing exploratory results cannot be reclassified as preregistered.
