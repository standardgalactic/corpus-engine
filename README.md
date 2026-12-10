# Corpus Engine

A local research intelligence system for extracting,
indexing, summarizing, and synthesizing a large
collection of LaTeX research manuscripts.

Author: Flyxion

## Architecture

The system separates primary source material from
computational interpretation.

- flyxion-corpus: primary research manuscripts
- corpus-inventory: provenance and inventory records
- corpus-engine: extraction and analytical machinery

## Processing pipeline

1. Discover and deduplicate LaTeX source files.
2. Extract titles, authors, dates, and abstracts.
3. Generate human-readable catalogue metadata.
4. Produce local language-model summaries.
5. Construct thematic and cross-manuscript syntheses.

## Scripts

- summarize.py: full-text hierarchical summarization
- extract_abstracts.py: title and abstract extraction
- clean_abstracts.py: LaTeX metadata normalization
- summarize_abstracts.py: abstract-level summarization

## Local inference

The engine uses Ollama with IBM Granite models.

Initial models:

- granite4.1:3b
- granite4.1:8b

Inference results are cached and associated with source
identifiers, model identities, and prompt versions.

## Installation

    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt

Install Ollama separately and make the required
Granite model available.

## Usage

    python3 extract_abstracts.py
    python3 clean_abstracts.py
    python3 summarize_abstracts.py --model granite4.1:3b

Completed summaries are preserved between runs.

## Initial corpus

December 9, 2026:

- 3,878 distinct LaTeX file contents
- 1,337 distinct title-abstract pairs
- 1,214 distinct cleaned titles
- 1,026 abstracts
- 216,635 abstract words

## Methodological principles

Primary sources remain unchanged.

Generated interpretations remain distinguishable
from authorial abstracts.

Exact deduplication does not erase source provenance.

Missing attribution does not imply external authorship.

Model-generated summaries are analytical aids,
not authoritative replacements for manuscripts.

The long-term objective is to reconstruct conceptual
relationships and intellectual development across
the research corpus using reproducible local inference.
