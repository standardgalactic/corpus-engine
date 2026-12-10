# Extraction Reproducibility

The full extracted manuscript dataset is not committed
to this repository because it substantially duplicates
the source corpus.

## Source corpus

The extraction scripts expect the source corpus at:

    ~/flyxion-corpus

The source repository is:

    https://github.com/standardgalactic/flyxion-corpus

The extraction manifest records the corpus revision
and the individual source-file hashes.

## Environment

Create a Python virtual environment and install the
extraction dependency:

    python3 -m venv .venv
    source .venv/bin/activate
    pip install pylatexenc==2.10

The exact Python version used for the recorded
extraction is preserved in the manifest.

## Regenerate extracted documents

    python3 -u extract_documents_resumable.py \
        --workers 4 --timeout 30

The extraction cache is local and regenerable.
Individual parser failures are recorded separately.

## Regenerate manuscript-family analysis

Install the analytical dependencies:

    pip install numpy scipy scikit-learn

Then run:

    python3 audit_manuscript_families.py
    python3 detect_manuscript_relationships.py
    python3 consolidate_manuscript_families.py

The committed family registry remains provisional.

## Verification

The extraction-manifest.json file records the expected
artifact hashes, sizes, record counts, parser hashes,
parser version, and source inventory.

Compare regenerated artifacts against the committed
manifest before replacing any reference records.

Exact byte-level equality may depend on execution
environment, serialization, source ordering, and
runtime-dependent metadata.

A matching record count alone does not establish
dataset equivalence.

## Experimental status

Structural eligibility is not equivalent to verified
authorship, extraction fidelity, or manuscript identity.

No confirmatory sample has been selected.
