# Corpus Engine: Research and Development Roadmap

**Author:** Flyxion  
**Date:** December 11, 2026  
**Status:** Active research and computational development

## 1. Project overview

Corpus Engine is a general-purpose computational framework for investigating the internal organisation, representational structure, historical development and conceptual dependencies of large document collections using deterministic text processing, local language models, vector embeddings and statistical analysis.

The initial experimental substrate is an extensive single-author research corpus spanning mathematical physics, cosmology, computational semantics, cognitive science, philosophy, institutional analysis and related disciplines.

The project has developed beyond its original objective of document acquisition and semantic categorization. Its current trajectory encompasses two complementary research programmes:

- **Representational sufficiency:** determining which properties of documents and document collections survive different forms of abstraction, compression, extraction and geometric aggregation.
- **Chronological intellectual evolution:** reconstructing the historical development of concepts, formal systems, explanatory commitments and relationships between research programmes.

These programmes can proceed independently in the near term. Their eventual integration will support the investigation of how intellectual structures develop over time and how different representational mechanisms preserve or obscure that development.

The computational machinery is intended to remain corpus-independent, notwithstanding the particular characteristics of the initial experimental collection.

## 2. Current computational foundation

### 2.1 Corpus acquisition

The initial acquisition process combined local filesystem inventories, authenticated GitHub repository enumeration, remote Git tree inspection, content-addressed deduplication and selective retrieval of missing source documents.

| Inventory measurement | Count |
|---|---:|
| Identified source repositories | 612 |
| Consolidated LaTeX file instances | 4,915 |
| Distinct LaTeX file contents | 3,878 |
| Extracted document records | 3,880 |
| Abstract-bearing document records | 1,217 |
| Structurally eligible experimental documents | 596 |
| Provisional title-based manuscript families | 464 |
| Consolidated leakage groups | 456 |
| Selected experimental manuscripts | 456 |

The selected experimental manuscripts contain approximately 3.24 million words of substantive extracted material.

These figures describe different stages of acquisition, extraction and eligibility determination. They must not be interpreted as interchangeable estimates of the number of independently authored works.

The acquired corpus is not necessarily exhaustive. Some remote repository inspections failed, historical versions have not been comprehensively retrieved, and associated non-LaTeX artifacts remain incompletely inventoried.

### 2.2 Abstract-derived analysis

The initial semantic analysis operated primarily on titles and authorial abstracts.

This phase established:

- Automated abstract extraction and normalization.
- Local language-model summarization.
- Structured conceptual categorization.
- Research-programme terminology inventories.
- Concept co-occurrence analysis.
- Abstract and conceptual-label embeddings.
- Agglomerative and K-means clustering.
- Automated cluster interpretation and naming.
- Editorial normalization of generated taxonomy labels.

The exploratory abstract inventory contained 1,337 distinct title–abstract records, of which 1,026 contained abstracts.

The resulting taxonomy constitutes a restricted-information interpretation of the corpus. It will be preserved as an experimental baseline rather than replaced when full-document analysis becomes available.

### 2.3 Full-document extraction

A resumable extraction pipeline was subsequently developed to recover identifiable introductions, substantive body sections, conclusions, authorship metadata and document structure.

The pipeline incorporates content-addressed caching, isolated extraction workers, timeout handling, extraction audits, parser regression tests and provisional manuscript-family identification.

Automated family consolidation reduces leakage between closely related versions but does not establish intellectual or statistical independence.

The current canonical manuscript selection is provisional. Historical analysis will require the retention and recovery of versions excluded by this selection process.

## 3. Research trajectory A: Representational sufficiency

### 3.1 Central research question

How much of a document must be retained, and in what representational form, for particular properties of that document to remain accessible?

Representational sufficiency is understood as task-dependent. A representation sufficient for identifying a document's subject may be insufficient for identifying its epistemic stance, mathematical machinery, evidential commitments or argumentative dependencies.

The Too Short to Represent hypothesis provides an initial motivation for investigating the limitations of abstract-length representations. The present project extends this concern into geometric preservation, semantic classification, epistemic interpretation and progressive evidential disclosure.

### 3.2 Representation conditions

The current experimental framework includes fourteen principal representation conditions.

| Condition | Representation |
|---|---|
| A | Title |
| B | Authorial abstract |
| C | Generatively compressed abstract |
| D | Length-matched abstract prefix |
| E | Length-matched introductory excerpt |
| F | Length-matched concluding excerpt |
| G | Abstract and introduction |
| H | Abstract, introduction and conclusion |
| I | Introduction-guided extended full-document summary |
| I2 | Unguided extended summary, approximately length-matched to I |
| J1 | Random substantive body excerpts, length-matched to B |
| J2 | Random substantive body excerpts, length-matched to I |
| K | Full-document summary, approximately length-matched to B |
| L | Aggregated full-text chunk embeddings |

Conditions J1 and J2 contain five independently seeded excerpt-selection replicates per eligible manuscript.

Condition L additionally supports normalized-mean, componentwise-maximum and section-balanced aggregation.

### 3.3 Current representation availability

The textual representation pipeline has produced 9,576 records, including successful representations and explicitly recorded unavailable or unsuccessful conditions.

| Condition | Accepted representations |
|---|---:|
| A | 456 |
| B | 456 |
| C | 456 |
| D | 456 |
| E | 360 |
| F | 242 |
| G | 456 |
| H | 456 |
| I | 447 |
| I2 | 125 |
| J1 | 2,273 |
| J2 | 2,196 |
| K | 100 |
| **Total accepted textual representations** | **8,479** |

Full-text embedding has been completed for all 456 selected manuscripts, comprising 12,511 chunk embeddings and 1,368 pooled document vectors across three aggregation policies.

All accepted textual representations have also been embedded in the same 768-dimensional coordinate space.

The computational foundation for comparative geometric evaluation is therefore substantially complete.

### 3.4 Completed exploratory findings

#### Sublinear generative compression scaling

The generated abstract summaries exhibit an exploratory power-law relationship between input and output token counts, with an estimated exponent of approximately 0.556.

This suggests sublinear output-length scaling under the particular model and prompting policy employed. It does not establish a universal compression law or demonstrate semantic preservation.

#### Aggregation-induced representational drift

Alternative aggregation policies applied to identical full-text chunk embeddings produce substantial differences in document geometry.

The divergence between normalized-mean and componentwise-maximum aggregation is strongly associated with document chunk count, with a Spearman correlation of approximately −0.941 between chunk count and pooling agreement.

This motivates controlled investigations of aggregation sensitivity, document length, section imbalance, internal dispersion and embedding anisotropy.

#### Source–referent agreement reversal

Comparisons between authorial abstracts, generative compression, length-matched prefix extraction and full-text embeddings reveal that the transformation preserving an immediate source most closely need not preserve the geometry of its larger referent most closely.

| Comparison | Mean cosine agreement |
|---|---:|
| Authorial abstract and full text | 0.926606 |
| Generated summary and abstract | 0.950988 |
| Extractive summary and abstract | 0.955511 |
| Generated summary and full text | 0.905061 |
| Extractive summary and full text | 0.894883 |

Generative compression exhibits weaker immediate-source agreement but stronger full-text agreement than prefix extraction.

The two evaluation criteria favour different compression mechanisms for 209 of the 456 manuscripts, approximately 45.83% of the population.

The original authorial abstract nevertheless remains superior to both compressed representations on average.

These observations establish a geometric distinction between source-relative preservation and referent-relative agreement. They do not establish recovery of omitted semantic information.

#### Dispersion-associated representational difficulty

Full-text chunk dispersion exhibits substantial negative correlations with abbreviated representations' agreement with full-text geometry.

| Representation | Spearman correlation |
|---|---:|
| Authorial abstract | −0.764009 |
| Generative compression | −0.726814 |
| Prefix extraction | −0.688328 |

The mathematical coupling between dispersion and the aggregated reference representation requires further investigation before these associations can be interpreted as intrinsic measures of conceptual complexity.

### 3.5 Immediate geometric evaluation

The next computational stage extends the completed four-condition comparison to the remaining representation conditions.

Evaluation will include:

- Individual document cosine agreement.
- Global interdocument similarity-rank preservation.
- Local neighbourhood preservation at multiple resolutions.
- Clustering agreement using adjusted Rand and adjusted mutual information measures.
- Paired comparisons on contrast-specific common populations.
- Replicate-sensitive evaluation of random excerpts.
- Sensitivity to full-text aggregation policies.
- Representation length and tokenizer sensitivity.
- Dependence on document dispersion and section structure.

Particular attention will be given to the following contrasts.

| Contrast | Research question |
|---|---|
| C versus D | Generative compression versus prefix extraction |
| E versus J1 | Introductory selection versus random body selection |
| F versus J1 | Concluding selection versus random body selection |
| I versus I2 | Effect of introductory guidance |
| I versus J2 | Extended generated representation versus random text |
| J1 versus J2 | Effect of increased random-excerpt length |
| B versus K | Abstract versus length-matched full-document synthesis |
| G versus H | Additional contribution of concluding material |
| H versus L | Selected structural sections versus full-text geometry |

Each comparison must retain its own eligible common population. Failed length matching must not be silently reclassified as successful matching.

Random-excerpt replicates will be analysed explicitly rather than prematurely averaged into a single representation.

### 3.6 Additional geometric controls

Subsequent controlled experiments should investigate whether the observed geometric effects persist under alternative measurement procedures.

These include whole-abstract extractive sentence selection, repeated generative sampling, controlled within-document chunk subsampling, alternative pooling policies, embedding centring and anisotropy diagnostics.

The present prefix-extraction baseline does not represent the strongest possible extractive summarization procedure.

Geometric agreement must remain distinct from semantic adequacy, factual fidelity and preservation of epistemic stance.

## 4. Research trajectory B: Chronological intellectual evolution

### 4.1 Central research question

How do concepts, mathematical constructions, explanatory commitments and relationships between research programmes emerge, develop, migrate, recombine and disappear over time?

A static semantic taxonomy cannot answer this question. Chronological reconstruction is a foundational prerequisite for investigating intellectual evolution.

The present corpus contains extensive conceptual relationships, but its acquisition and deduplication procedures were not designed to preserve a complete historical sequence.

Historical reconstruction therefore requires a separate provenance-oriented acquisition process.

### 4.2 Canonical and historical populations

Two distinct corpus populations will be maintained.

The canonical population represents the current or provisionally selected state of each manuscript family.

The historical population represents the surviving sequence of document versions, associated artifacts and dated observations through which that state developed.

A manuscript version excluded from the canonical population may be essential to the historical population.

Historical versions must not be discarded merely because they are highly similar to later manuscripts. Small textual changes may document significant conceptual corrections, abandoned hypotheses, terminological transitions or mathematical refinements.

### 4.3 Co-document acquisition

The historical acquisition process will extend beyond LaTeX source files.

Associated artifacts may include compiled PDFs, earlier source versions, Markdown adaptations, supplementary code, computational notebooks, audio overviews, transcripts, bibliographic records and archived research conversations.

These associated artifacts are provisionally termed co-documents.

Co-documents may preserve chronological evidence that is absent from the currently available manuscript source.

The acquisition process will begin with the existing source-repository inventory and expand selectively where references, migrations or historical dependencies identify additional relevant repositories.

### 4.4 Remote repository inventory

The initial historical acquisition stage will enumerate relevant artifacts in the identified GitHub source repositories.

For each candidate artifact, the inventory should preserve:

- Repository identity and repository-relative path.
- Artifact type and size.
- Git blob identifier and independently computed content hash where available.
- Current branch or reference.
- Candidate manuscript-family associations.
- Local availability.
- Retrieval status.
- Historical evidence availability.

Local artifacts should be indexed before remote retrieval to minimize unnecessary downloads.

Remote acquisition must be resumable, content-addressed and auditable. Rate limits, inaccessible repositories, failed retrievals and incomplete histories must be recorded explicitly.

Large binary artifacts should be stored separately from the lightweight computational engine where appropriate.

### 4.5 PDF acquisition and metadata extraction

PDFs constitute an important independent source of historical evidence.

The PDF acquisition pipeline should recover document titles, author fields, embedded creation and modification timestamps, title-page dates, producer metadata, page counts, extracted text and content fingerprints.

PDFs may preserve earlier manuscript editions even when the corresponding LaTeX source has been overwritten or removed.

Associating PDFs with manuscripts should combine filename evidence, normalized titles, authorship metadata, textual similarity and, where available, source compilation relationships.

PDF metadata must not be treated as authoritative evidence of original composition. Recompilation, copying, metadata editing and retrospective publication can produce misleading dates.

Original PDF bytes and metadata should be preserved without modification.

### 4.6 Git history reconstruction

Git history acquisition should recover the earliest surviving appearance and subsequent development of relevant document paths and contents.

The system should distinguish:

| Historical observation | Meaning |
|---|---|
| Repository creation | Establishment of the repository |
| First surviving path appearance | Earliest recoverable occurrence at a particular path |
| First surviving blob appearance | Earliest recoverable occurrence of particular content |
| Git author date | Declared authorship timestamp of a commit |
| Git committer date | Recorded commit-construction timestamp |
| Path migration | Movement or renaming of an artifact |
| Substantive revision | Change to intellectual content |
| Formatting revision | Change primarily to presentation |
| Latest surviving modification | Most recent recoverable change |

History retrieval should account for renamed files, duplicated artifacts, repository migrations, squashed commits and rewritten histories.

The acquisition strategy may combine existing local Git histories, selectively cloned remote repositories, GitHub API queries and historical blob retrieval.

Deleted or inaccessible histories cannot be assumed recoverable.

### 4.7 Chronological evidence ledger

Chronological reconstruction should not reduce every manuscript to a single date.

Instead, each manuscript family and historical version should maintain an append-only evidence ledger containing individual dated observations.

A chronological observation should record its source, event type, timestamp, original date precision, timezone where applicable, associated artifact, content hash, reliability classification and any conflicting evidence.

The ledger should distinguish at least:

- Earliest observed evidence of a related idea.
- Earliest surviving evidence of a manuscript version.
- Declared manuscript dates.
- Earliest surviving compilation.
- Earliest surviving repository appearance.
- Earliest documented dissemination.
- Latest substantive revision.
- Latest surviving compilation or publication state.

An observed appearance establishes that the corresponding artifact existed no later than the recorded event, subject to the reliability of that evidence. It does not necessarily establish when the artifact originated.

Uncertain or conflicting dates must remain visible.

### 4.8 Historical version alignment

Recovered artifacts should be associated with manuscript families while preserving distinctions between individual versions.

Exact content identity, probable version relationships, conceptual derivation and cross-document similarity must remain separate relationship types.

Historical alignment may use title similarity, textual fingerprints, section correspondence, citation overlap, structural comparison and embedding similarity.

Automated associations should carry confidence and provenance information. Similarity alone must not establish historical descent.

The resulting version registry should support the reconstruction of substantive changes between successive surviving states of a manuscript.

### 4.9 Chronological corpus snapshots

Once sufficient provenance has been recovered, the system will construct successive historical corpus states:

\[
\mathcal C(t_1),\mathcal C(t_2),\ldots,\mathcal C(t_n).
\]

Each state should contain only document versions whose availability by the corresponding cutoff is supported by the chronological evidence policy.

Where dates are uncertain, the system may construct conservative and permissive snapshots rather than impose an unjustified total ordering.

Temporal resolution should be determined by evidence quality and corpus density. Monthly snapshots may provide an initial working resolution, with finer-grained reconstruction where supported.

Later manuscript versions must not silently substitute for earlier versions in historical snapshots.

### 4.10 Conceptual genealogy

The historical snapshots will support the reconstruction of conceptual trajectories.

The analysis should investigate:

- First documented appearances of concepts.
- Terminological stabilization and renaming.
- Emergence of mathematical definitions.
- Development of informal ideas into formal systems.
- Migration of concepts between research programmes.
- Recombination of previously distinct conceptual structures.
- Changes in epistemic commitments.
- Abandonment, correction and replacement of earlier hypotheses.
- Emergence of new relationships between established concepts.

Concept identity must not be equated with lexical identity. Different expressions may denote a developing common concept, while an unchanged expression may acquire substantially different meanings.

Historical influence should be represented as an evidence-supported hypothesis rather than inferred automatically from temporal precedence and semantic similarity.

### 4.11 Chronological geometric evaluation

The existing embedding infrastructure will be extended to historical versions and corpus snapshots.

Potential measurements include conceptual centroid movement, neighbourhood turnover, research-programme differentiation, changes in conceptual dispersion, emergence of cross-programme relationships and geometric trajectories of individual manuscript families.

A fixed embedding model should be retained across historical snapshots where possible so that observed changes are not confounded with changes in the embedding coordinate system.

Historical comparisons must also account for changing corpus size, composition and sampling density.

Embedding trajectories provide evidence of representational change. They do not independently establish the historical development of meaning.

## 5. Research trajectory C: Full-document conceptual analysis

### 5.1 Reconstructing the taxonomy

The original abstract-derived categorization and taxonomy will eventually be reconstructed using substantive full-document evidence.

This is not merely an operation to improve the existing taxonomy. It constitutes an experimental comparison between interpretations formed under different levels of representational access.

Parallel taxonomies should be preserved for:

| Taxonomy | Evidence |
|---|---|
| Restricted | Titles and abstracts |
| Geometry-assisted | Abstracts and geometric metadata |
| Extended | Hierarchical full-document summaries |
| Full-document | Substantive manuscript evidence |
| Historical | Evidence available within chronological snapshots |
| Retrospective | Complete surviving corpus context |

The full-document taxonomy should be generated independently before comparison with the abstract-derived taxonomy, reducing the risk of inheriting its assumptions.

### 5.2 Full-document classification

The structured classification pipeline should be repeated using full-document evidence to identify domains, conceptual families, formal frameworks, methodologies, distinctive terminology, research questions, central claims, document types and epistemic status.

The analysis should compare category additions, omissions, substitutions, changes in specificity and changes in epistemic interpretation.

Particular attention should be given to cases in which a document discusses a proposition critically but an abbreviated representation misleadingly suggests endorsement.

### 5.3 Large monograph processing

Very large monographs require a separate chapter-aware processing strategy.

The Smoothness Paradox is an important example of a work excluded from the current structurally eligible experimental population despite its significance to the broader research corpus.

A dedicated monograph pipeline should preserve section, chapter and part structure, mathematical dependencies, internal citations and historical relationships with constituent essays.

The resulting representations should not be treated as directly interchangeable with ordinary article-length representations without appropriate controls.

## 6. Research trajectory D: Progressive disclosure and judgement revision

### 6.1 Experimental motivation

The Too Short to Represent hypothesis can be investigated by allowing a summarizer or classifier to form an initial interpretation from restricted evidence and subsequently examining how that interpretation changes as additional evidence becomes available.

The object of investigation is not merely the final summary, but the trajectory of interpretative revision.

### 6.2 Evidence disclosure conditions

A proposed disclosure sequence is:

| Stage | Evidence |
|---|---|
| 0 | Title |
| 1 | Authorial abstract |
| 2 | Abstract and abstract-derived geometric context |
| 3 | Abstract and full-text-derived geometric context |
| 4 | Abstract, introduction and conclusion |
| 5 | Selected substantive passages |
| 6 | Hierarchical full-document summary |
| 7 | Complete substantive manuscript accessed through chunks |
| 8 | Historically preceding research context |
| 9 | Complete retrospective corpus context |

This sequence is provisional. Independent factorial comparisons should supplement sequential disclosure so that information-channel effects can be distinguished from ordering effects.

Full-text-derived geometry constitutes indirect full-document evidence and must not be classified as abstract-only access.

### 6.3 Structured interpretative assessments

At each stage, the model should produce a structured assessment of the document's topic, claims, epistemic stance, methodology, mathematical machinery, argumentative organisation, evidential commitments and conceptual relationships.

Assessments should be preserved before additional evidence is disclosed.

Where possible, claims should be accompanied by evidence references, uncertainty declarations and explicit statements of unresolved questions.

### 6.4 Independent reassessment and sequential revision

Two complementary experimental procedures are required.

Sequential revision preserves the previous assessment and asks the model to reconsider it in light of additional evidence.

Independent reassessment supplies the expanded evidence without exposing the model to its earlier interpretation.

Comparing these procedures will help distinguish representational insufficiency from interpretative anchoring and failures of corrective revision.

### 6.5 Geometry-assisted interpretation

Geometric metadata may include document dispersion, section similarity, nearest-neighbour relationships, cluster assignments, pooling sensitivity and agreement between alternative representations.

The experiment should investigate whether such metadata improves interpretation, encourages appropriate uncertainty or introduces misleading associations.

Raw embedding coordinates should not be presumed directly interpretable by a language model.

The informational provenance of geometric features must be recorded, including whether they were derived from abstracts, full documents or surrounding corpus context.

### 6.6 Evaluation

Progressive disclosure should be evaluated through judgement changes, correction rates, error persistence, uncertainty calibration, evidence attribution and agreement with independently established reference annotations.

Interpretative stability must not be equated with correctness.

The final full-document model assessment is not automatically semantic ground truth.

## 7. Integration of chronological and representational evaluation

The two principal research trajectories converge when representational sufficiency is evaluated against historically reconstructed intellectual development.

An abstract may adequately represent a manuscript's current subject while failing to preserve the historical novelty of its contribution.

Similarly, a retrospective summary may describe an early manuscript using conceptual distinctions that emerged only in later research.

The integrated framework should distinguish:

**Synchronic representation:** interpretation of the corpus as a contemporaneously available collection.

**Diachronic representation:** interpretation of the corpus through its successive historical states.

**Retrospective interpretation:** interpretation of earlier works using later intellectual developments.

**Historically restricted interpretation:** interpretation using only evidence supported as available by the relevant chronological cutoff.

These distinctions will permit investigation of whether compression preserves conceptual transitions, whether abbreviated representations obscure intellectual novelty, and whether retrospective classification introduces historical anachronism.

Historical information restrictions apply to supplied corpus evidence. They cannot guarantee that a pretrained model lacks prior knowledge of later material.

## 8. Statistical and methodological constraints

The initial experimental corpus is a single-author, intellectually interconnected collection rather than a random sample of independently authored scientific documents.

Shared terminology, formal machinery, conceptual commitments, rhetorical habits and historical inheritance introduce dependencies extending across manuscript families and nominal subject categories.

The existing manuscript-family consolidation addresses primarily version-related leakage. It does not establish statistical independence.

Observed finite-population statistics characterize the selected corpus directly. Bootstrap intervals remain exploratory resampling summaries rather than calibrated estimates of uncertainty for a general scientific population.

Research-programme sensitivity analysis, chronological block analysis and leave-one-programme-out evaluation may help characterize dependence, but overlapping research programmes complicate the construction of independent blocks.

External replication on independently authored corpora is required before broad claims about scientific document compression or intellectual evolution can be established.

All current geometric findings remain exploratory. Independent semantic reference annotations, external validation and confirmatory protocol freezing remain incomplete.

## 9. Engineering development

The computational framework should progressively separate corpus-specific configuration from reusable infrastructure.

The intended architecture includes ingestion, provenance acquisition, extraction, normalization, tokenization, representation generation, embedding, classification, clustering, chronological reconstruction, evaluation and reporting.

Development priorities include:

- Content-addressed artifact storage.
- Resumable remote acquisition.
- Explicit historical provenance schemas.
- Versioned extraction and inference policies.
- Reproducible model and tokenizer identification.
- Atomic and durable checkpointing.
- Automated cache-corruption recovery.
- Contrast-specific evaluation populations.
- Historical snapshot construction.
- Independent semantic annotation interfaces.
- Regression tests and reproducibility manifests.
- Corpus-independent configuration and command-line interfaces.

Historical artifacts must not be silently rewritten during normalization. Corrections to extracted metadata should remain distinguishable from modifications to original source documents.

## 10. Parallel execution roadmap

The immediate research programme deliberately permits progress in either of two directions.

### Track A: Computational and geometric evaluation

| Milestone | Status |
|---|---|
| Corpus acquisition and extraction | Completed provisionally |
| Abstract-derived taxonomy | Completed exploratorily |
| Representation generation | Completed with recorded availability limitations |
| Full-text embeddings | Completed |
| Textual representation embeddings | Completed |
| Pooling sensitivity analysis | Completed exploratorily |
| Abstract compression geometry comparison | Completed exploratorily |
| All-condition geometric comparisons | Next |
| Alternative extraction and pooling controls | Planned |
| Full-document conceptual classification | Planned |
| Progressive disclosure experiments | Planned |
| Independent semantic evaluation | Pending |

### Track B: Historical and chronological reconstruction

| Milestone | Status |
|---|---|
| Source-repository inventory | Available |
| Local co-document inventory | Next |
| Remote PDF and co-document inventory | Next |
| Selective artifact retrieval | Planned |
| PDF metadata extraction | Planned |
| Git history acquisition | Planned |
| Historical version alignment | Planned |
| Chronological evidence ledger | Planned |
| Historical corpus snapshots | Planned |
| Conceptual trajectory reconstruction | Planned |
| Chronological geometric evaluation | Planned |
| Historically restricted interpretation | Planned |

Track A can proceed immediately using the existing representation matrices.

Track B can proceed immediately using the existing repository and document inventories.

Neither track requires completion of the other for its initial stages. Their eventual integration requires reliable historical version alignment, explicit chronological uncertainty and full-document representations.

## 11. Intended publications

### Representational Sufficiency

*Representational Sufficiency: Localizing Information Loss Across Textual, Generative, and Geometric Representations*

This research paper will investigate the preservation and transformation of document properties under abstraction, compression, extraction, summarization and geometric aggregation.

### Computational Corpus Analysis

*Computational Corpus Analysis: From Document Acquisition to Semantic Knowledge Discovery*

*An Experimental Introduction to Data Science Using Local Language Models*

This textbook will develop the computational and statistical methodology through reproducible experiments, including data acquisition, provenance, deduplication, extraction, embeddings, clustering, classification, uncertainty and historical analysis.

### Intellectual evolution and conceptual genealogy

A prospective research publication will investigate the historical development of an interconnected research corpus through chronological reconstruction, version analysis, conceptual trajectories and evolving mathematical relationships.

Its final title and scope will depend on the quality and completeness of the recovered historical evidence.

## 12. Long-term objective

The long-term objective is to construct a reusable computational methodology for studying intellectual objects not merely as static collections of texts, but as evolving systems of distinctions, representations, dependencies and corrective processes.

The framework should support investigation of what a document represents, what is preserved when that representation is transformed, how its interpretation changes under expanded evidential access, and how its conceptual organisation emerged through time.

The current corpus provides an extensive experimental substrate for developing this methodology.

Its eventual applicability to other authors, scientific disciplines, institutional archives and historical document collections remains a central engineering and empirical objective.
