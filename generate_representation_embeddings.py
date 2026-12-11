"""Embed accepted textual representations under conditions A-K."""

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np

from corpus_configuration import inventory_directory
from corpus_engine.embedding import (
    CachedEmbedder,
    fingerprint,
    normalize,
)
from corpus_engine.tokenization import (
    GGUFTokenizer,
    resolve_ollama_model,
    file_sha256,
)
from generate_fulltext_embeddings import (
    MODEL,
    PREFIX,
    CHUNK_SIZE,
    OVERLAP,
    section_chunks,
    save_vectors,
    write_json,
    sha256,
)

VERSION = "representation-embeddings-v1"

REFERENCE_RUN = "f6d931bbdce6e6a0"

ACCEPTED = {
    "ok",
    "ok_exact",
    "ok_approximate",
}

EXPECTED = {
    "A": 456,
    "B": 456,
    "C": 456,
    "D": 456,
    "E": 360,
    "F": 242,
    "G": 456,
    "H": 456,
    "I": 447,
    "I2": 125,
    "J1": 2273,
    "J2": 2196,
    "K": 100,
}

SEEDS = {42, 137, 271, 577, 997}


def read_jsonl(path):
    with path.open() as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def accepted(record):
    return (
        record.get("status") in ACCEPTED
        and isinstance(record.get("text"), str)
        and bool(record["text"].strip())
        and isinstance(record.get("token_count"), int)
        and record["token_count"] > 0
    )


def load_representations(root, population):
    base = root / "representations"

    sources = {
        "extractive": (
            base / "extractive-v1"
            / "full/representations.jsonl"
        ),
        "abstract_compression": (
            base / "abstract-compression-v1"
            / "full/representations.jsonl"
        ),
        "hierarchical": (
            base / "hierarchical-population-v1"
            / "192e0f320c52ae69"
            / "full/representations.jsonl"
        ),
    }

    records = []
    source_manifest = {}
    identities = set()
    replicate_keys = set()
    counts = Counter()
    excluded = Counter()

    for family, path in sources.items():
        source_manifest[family] = {
            "path": str(path.relative_to(root)),
            "sha256": file_sha256(path),
        }

        for record in read_jsonl(path):
            doc = record["document_id"]
            condition = record["condition"]

            if doc not in population:
                raise RuntimeError(
                    f"Unexpected document: {doc}"
                )

            if condition not in EXPECTED:
                raise RuntimeError(
                    f"Unexpected condition: {condition}"
                )

            if not accepted(record):
                excluded[
                    f"{condition}:{record['status']}"
                ] += 1
                continue

            seed = record.get("random_seed")

            if condition in {"J1", "J2"}:
                if seed not in SEEDS:
                    raise RuntimeError(
                        f"Missing or invalid seed: "
                        f"{doc} {condition} {seed}"
                    )
            else:
                seed = None

            replicate_key = (doc, condition, seed)

            if replicate_key in replicate_keys:
                raise RuntimeError(
                    f"Duplicate replicate: {replicate_key}"
                )

            replicate_keys.add(replicate_key)

            source_id = record.get("representation_id")

            embedding_id = fingerprint({
                "document_id": doc,
                "condition": condition,
                "random_seed": seed,
                "source_representation_id": source_id,
                "text_sha256": sha256(record["text"]),
            })

            if embedding_id in identities:
                raise RuntimeError(
                    f"Duplicate identity: {embedding_id}"
                )

            identities.add(embedding_id)

            records.append({
                "embedding_id": embedding_id,
                "source_representation_id": source_id,
                "document_id": doc,
                "leakage_group_id": population[doc][
                    "leakage_group_id"
                ],
                "condition": condition,
                "random_seed": seed,
                "source_status": record["status"],
                "source_token_count": record["token_count"],
                "source_family": family,
                "text_sha256": sha256(record["text"]),
                "text": record["text"],
            })

            counts[condition] += 1

    if dict(counts) != EXPECTED:
        raise RuntimeError(
            f"Accepted population changed: {dict(counts)}"
        )

    records.sort(key=lambda r: (
        r["document_id"],
        r["condition"],
        r["random_seed"] or 0,
    ))

    return records, source_manifest, dict(excluded)


def make_chunks(tokenizer, record):
    text = record["text"]

    # Preserve the original text exactly whenever
    # it fits into one embedding request.
    input_tokens = tokenizer.count(PREFIX + text)

    if input_tokens <= CHUNK_SIZE:
        return [{
            "section": "representation",
            "token_start": 0,
            "token_end": tokenizer.count(text),
            "embedding_input_tokens": input_tokens,
            "text_sha256": sha256(text),
            "text": text,
        }]

    return list(
        section_chunks(
            tokenizer,
            text,
            "representation",
        )
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--limit-documents",
        type=int,
    )

    parser.add_argument(
        "--batch-records",
        type=int,
        default=64,
    )

    args = parser.parse_args()

    if args.batch_records <= 0:
        raise ValueError("Invalid batch size")

    root = inventory_directory()

    population_path = (
        root / "selected-manuscripts.json"
    )

    selected = json.loads(
        population_path.read_text()
    )

    population = {
        r["document_id"]: r for r in selected
    }

    if len(population) != 456:
        raise RuntimeError("Unexpected population size")

    records, sources, excluded = (
        load_representations(root, population)
    )

    reference_path = (
        root / "representations"
        / "fulltext-embeddings-v1"
        / REFERENCE_RUN
        / "run-manifest.json"
    )

    reference = json.loads(
        reference_path.read_text()
    )

    tokenizer = GGUFTokenizer(
        resolve_ollama_model(MODEL)
    )

    tokenizer_hash = tokenizer.fingerprint()

    # Reuse the full-text embedding cache.
    embedder = CachedEmbedder(
        MODEL,
        root / "embedding-cache"
        / "fulltext-embeddings-v1",
        prefix=PREFIX,
    )

    if embedder.identity != reference["embedding"]:
        raise RuntimeError(
            "Embedding identity differs from condition L"
        )

    if tokenizer_hash != reference["tokenizer_sha256"]:
        raise RuntimeError(
            "Tokenizer differs from condition L"
        )

    if CHUNK_SIZE != reference["chunk_size"]:
        raise RuntimeError("Chunk size mismatch")

    if OVERLAP != reference["overlap"]:
        raise RuntimeError("Overlap mismatch")

    if (
        file_sha256(population_path)
        != reference["population_sha256"]
    ):
        raise RuntimeError(
            "Population differs from condition L"
        )

    module_paths = {
        "runner": Path(__file__),
        "fulltext_runner": (
            Path(__file__).parent
            / "generate_fulltext_embeddings.py"
        ),
        "embedding_module": (
            Path(__file__).parent
            / "corpus_engine/embedding.py"
        ),
        "tokenizer_module": (
            Path(__file__).parent
            / "corpus_engine/tokenization.py"
        ),
    }

    code_hashes = {
        name: file_sha256(path)
        for name, path in module_paths.items()
    }

    for name, reference_key in (
        ("fulltext_runner", "runner_sha256"),
        ("embedding_module", "embedding_module_sha256"),
        ("tokenizer_module", "tokenizer_module_sha256"),
    ):
        if code_hashes[name] != reference[reference_key]:
            raise RuntimeError(
                f"Implementation differs from L: {name}"
            )

    identity = {
        "version": VERSION,
        "reference_run_identity": reference["run_identity"],
        "population_sha256": file_sha256(population_path),
        "embedding": embedder.identity,
        "tokenizer_sha256": tokenizer_hash,
        "chunk_size": CHUNK_SIZE,
        "overlap": OVERLAP,
        "pooling": "normalized_mean",
        "short_text_policy": "preserve_original",
        "long_text_policy": "continuous_token_windows",
        "accepted_statuses": sorted(ACCEPTED),
        "sources": sources,
        "code_sha256": code_hashes,
    }

    run_id = fingerprint(identity)

    output = (
        root / "representations"
        / VERSION / run_id[:16]
    )

    output.mkdir(parents=True, exist_ok=True)

    write_json(
        output / "run-manifest.json",
        {**identity, "run_identity": run_id},
    )

    if args.limit_documents is not None:
        if args.limit_documents <= 0:
            raise ValueError("Invalid document limit")

        ids = {
            r["document_id"]
            for r in selected[:args.limit_documents]
        }

        records = [
            r for r in records
            if r["document_id"] in ids
        ]

    started = time.monotonic()

    metadata = []
    pooled_vectors = []
    chunk_vectors = []
    total_chunks = 0

    for offset in range(
        0, len(records), args.batch_records
    ):
        batch = records[
            offset:offset + args.batch_records
        ]

        flat_chunks = []
        boundaries = []

        for record in batch:
            chunks = make_chunks(tokenizer, record)

            if not chunks:
                raise RuntimeError(
                    "Empty representation chunks"
                )

            start = len(flat_chunks)
            flat_chunks.extend(chunks)
            end = len(flat_chunks)

            boundaries.append((start, end))

        vectors = embedder.embed([
            chunk["text"]
            for chunk in flat_chunks
        ])

        if vectors.shape != (len(flat_chunks), 768):
            raise RuntimeError(
                f"Unexpected embedding shape: "
                f"{vectors.shape}"
            )

        for record, (start, end) in zip(
            batch, boundaries
        ):
            subset = vectors[start:end]
            chunks = flat_chunks[start:end]

            pooled = normalize(
                subset.mean(axis=0)
            )

            metadata.append({
                **{
                    k: v for k, v in record.items()
                    if k != "text"
                },
                "run_identity": run_id,
                "matrix_row": len(pooled_vectors),
                "embedding_token_count": (
                    tokenizer.count(record["text"])
                ),
                "chunk_count": len(chunks),
                "chunk_start": total_chunks,
                "chunk_end": total_chunks + len(chunks),
                "chunks": [
                    {
                        k: v for k, v in chunk.items()
                        if k != "text"
                    }
                    for chunk in chunks
                ],
            })

            pooled_vectors.append(pooled)
            chunk_vectors.append(subset)
            total_chunks += len(chunks)

        print(
            f"{len(metadata)}/{len(records)} "
            f"representations | "
            f"{total_chunks} chunks | "
            f"{time.monotonic()-started:.1f}s",
            flush=True,
        )

    matrix = np.stack(pooled_vectors)
    all_chunks = np.concatenate(
        chunk_vectors, axis=0
    )

    assert matrix.shape == (len(records), 768)
    assert all_chunks.shape == (total_chunks, 768)

    for array in (matrix, all_chunks):
        assert np.isfinite(array).all()
        assert np.allclose(
            np.linalg.norm(array, axis=1),
            1.0,
            atol=1e-5,
        )

    destination = output / (
        f"pilot-{args.limit_documents}"
        if args.limit_documents is not None
        else "full"
    )

    destination.mkdir(exist_ok=True)

    save_vectors(
        destination / "representation-embeddings.npz",
        {
            "normalized_mean": matrix,
            "chunks": all_chunks,
        },
    )

    write_json(
        destination / "representation-index.json",
        metadata,
    )

    audit = {
        "run_identity": run_id,
        "reference_run_identity": reference["run_identity"],
        "documents": len({
            r["document_id"] for r in metadata
        }),
        "embedded_representations": len(metadata),
        "total_chunks": total_chunks,
        "embedding_dimension": 768,
        "condition_counts": dict(Counter(
            r["condition"] for r in metadata
        )),
        "single_chunk_representations": sum(
            r["chunk_count"] == 1
            for r in metadata
        ),
        "multiple_chunk_representations": sum(
            r["chunk_count"] > 1
            for r in metadata
        ),
        "excluded_source_records_full_population": excluded,
        "cache_hits_current_invocation": embedder.cache_hits,
        "generated_vectors_current_invocation": (
            embedder.generated_vectors
        ),
        "api_calls_current_invocation": embedder.api_calls,
        "current_invocation_seconds": (
            time.monotonic() - started
        ),
        "numerical_validation": "passed",
        "confirmatory_population_frozen": False,
    }

    write_json(destination / "audit.json", audit)

    print(json.dumps(audit, indent=2))
    print("Output:", destination)


if __name__ == "__main__":
    main()
