"""Construct condition L: full-text geometric representations."""

import argparse
import hashlib
import json
import os
import time
from collections import defaultdict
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

VERSION = "fulltext-embeddings-v1"
MODEL = "nomic-embed-text"
PREFIX = "clustering: "
CHUNK_SIZE = 512
OVERLAP = 64
SECTIONS = ("introduction", "body", "conclusion")


def sha256(text):
    return hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()


def write_json(path, record):
    temporary = path.with_suffix(".tmp")

    with temporary.open("w", encoding="utf-8") as f:
        json.dump(
            record,
            f,
            indent=2,
            ensure_ascii=False,
        )
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())

    temporary.replace(path)

    directory = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def section_chunks(tokenizer, text, section):
    tokens = tokenizer.encode(text)
    start = 0

    while start < len(tokens):
        end = min(
            start + CHUNK_SIZE,
            len(tokens),
        )

        # Adjust boundaries to preserve valid UTF-8 and
        # keep the prefixed input within the token budget.
        while end > start:
            try:
                decoded = tokenizer.decode(
                    tokens[start:end]
                )
            except UnicodeDecodeError:
                end -= 1
                continue

            actual = tokenizer.count(
                PREFIX + decoded
            )

            if actual <= CHUNK_SIZE:
                break

            end -= 1

        if end <= start:
            raise RuntimeError(
                "Cannot construct valid token window"
            )

        yield {
            "section": section,
            "token_start": start,
            "token_end": end,
            "source_token_count": end - start,
            "embedding_input_tokens": actual,
            "text_sha256": sha256(decoded),
            "text": decoded,
        }

        if end == len(tokens):
            break

        next_start = max(
            start + 1,
            end - OVERLAP,
        )

        # Avoid beginning inside a Unicode character.
        while next_start < end:
            try:
                tokenizer.decode(
                    tokens[next_start:end]
                )
                break
            except UnicodeDecodeError:
                next_start += 1

        start = next_start


def pool(vectors, chunks):
    section_vectors = defaultdict(list)

    for vector, chunk in zip(vectors, chunks):
        section_vectors[
            chunk["section"]
        ].append(vector)

    section_means = [
        normalize(
            np.mean(section_vectors[section], axis=0)
        )
        for section in SECTIONS
        if section_vectors[section]
    ]

    return {
        "normalized_mean": normalize(
            np.mean(vectors, axis=0)
        ),
        "componentwise_max": normalize(
            np.max(vectors, axis=0)
        ),
        "section_balanced_mean": normalize(
            np.mean(section_means, axis=0)
        ),
    }


def save_vectors(path, vectors):
    temporary = path.with_suffix(".tmp")

    with temporary.open("wb") as f:
        np.savez_compressed(f, **vectors)
        f.flush()
        os.fsync(f.fileno())

    temporary.replace(path)

    directory = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()

    root = inventory_directory()
    population_path = root / "selected-manuscripts.json"

    selected = json.loads(
        population_path.read_text()
    )

    if args.limit is not None:
        if args.limit <= 0:
            raise ValueError("Limit must be positive")
        selected = selected[:args.limit]

    population = {
        r["document_id"]: r for r in selected
    }

    tokenizer = GGUFTokenizer(
        resolve_ollama_model(MODEL)
    )

    embedder = CachedEmbedder(
        MODEL,
        root / "embedding-cache" / VERSION,
        prefix=PREFIX,
    )

    identity = {
        "version": VERSION,
        "inventory": root.name,
        "population_sha256": file_sha256(
            population_path
        ),
        "embedding": embedder.identity,
        "tokenizer_sha256": tokenizer.fingerprint(),
        "chunk_size": CHUNK_SIZE,
        "overlap": OVERLAP,
        "sections": SECTIONS,
        "runner_sha256": file_sha256(__file__),
        "embedding_module_sha256": file_sha256(
            Path(__file__).parent
            / "corpus_engine/embedding.py"
        ),
        "tokenizer_module_sha256": file_sha256(
            Path(__file__).parent
            / "corpus_engine/tokenization.py"
        ),
    }

    run_id = fingerprint(identity)

    output = (
        root / "representations"
        / VERSION / run_id[:16]
    )

    completed = output / "completed"
    completed.mkdir(parents=True, exist_ok=True)

    write_json(
        output / "run-manifest.json",
        {**identity, "run_identity": run_id},
    )

    started = time.monotonic()
    seen = set()
    records = []

    with (
        root / "eligible-documents.jsonl"
    ).open() as source:

        for line in source:
            document = json.loads(line)
            doc = document["id"]

            if doc not in population:
                continue

            if doc in seen:
                raise RuntimeError(
                    f"Duplicate document {doc}"
                )

            seen.add(doc)

            metadata_path = completed / f"{doc}.json"
            vectors_path = completed / f"{doc}.npz"

            section_hashes = {
                section: sha256(
                    document[section]
                )
                for section in SECTIONS
            }

            cached = False

            if (
                metadata_path.exists()
                and vectors_path.exists()
            ):
                try:
                    record = json.loads(
                        metadata_path.read_text()
                    )

                    cached = (
                        record["run_identity"] == run_id
                        and record["document_id"] == doc
                        and record["section_hashes"]
                        == section_hashes
                        and record["vectors_sha256"]
                        == file_sha256(vectors_path)
                    )

                except (
                    ValueError, OSError, KeyError
                ):
                    cached = False

            if cached:
                records.append(record)
                print(
                    f"{len(seen)}/{len(population)} "
                    f"cached {document['title'][:65]}",
                    flush=True,
                )
                continue

            before = time.monotonic()
            chunks = []

            for section in SECTIONS:
                chunks.extend(
                    section_chunks(
                        tokenizer,
                        document[section],
                        section,
                    )
                )

            if not chunks:
                raise RuntimeError(
                    f"No chunks for {doc}"
                )

            vectors = embedder.embed([
                chunk["text"]
                for chunk in chunks
            ])

            pooled = pool(vectors, chunks)

            save_vectors(
                vectors_path,
                {"chunks": vectors, **pooled},
            )

            record = {
                "condition": "L",
                "status": "ok",
                "document_id": doc,
                "leakage_group_id": population[doc][
                    "leakage_group_id"
                ],
                "title": document["title"],
                "run_identity": run_id,
                "section_hashes": section_hashes,
                "chunk_count": len(chunks),
                "embedding_dimension": vectors.shape[1],
                "chunks": [
                    {
                        k: v
                        for k, v in chunk.items()
                        if k != "text"
                    }
                    for chunk in chunks
                ],
                "vectors_file": vectors_path.name,
                "vectors_sha256": file_sha256(
                    vectors_path
                ),
                "elapsed_seconds": (
                    time.monotonic() - before
                ),
            }

            write_json(metadata_path, record)
            records.append(record)

            print(
                f"{len(seen)}/{len(population)} "
                f"{len(chunks)} chunks "
                f"{record['elapsed_seconds']:.1f}s "
                f"{document['title'][:65]}",
                flush=True,
            )

    if seen != set(population):
        raise RuntimeError(
            "Incomplete population traversal"
        )

    destination = output / (
        f"pilot-{args.limit}"
        if args.limit else "full"
    )
    destination.mkdir(exist_ok=True)

    records.sort(
        key=lambda r: r["document_id"]
    )

    matrices = defaultdict(list)

    for record in records:
        path = completed / record["vectors_file"]

        with np.load(
            path, allow_pickle=False
        ) as vectors:
            for method in (
                "normalized_mean",
                "componentwise_max",
                "section_balanced_mean",
            ):
                matrices[method].append(
                    vectors[method]
                )

    save_vectors(
        destination / "document-embeddings.npz",
        {
            method: np.stack(vectors)
            for method, vectors in matrices.items()
        },
    )

    write_json(
        destination / "document-index.json",
        records,
    )

    audit = {
        "run_identity": run_id,
        "population_size": len(population),
        "completed_documents": len(records),
        "total_chunks": sum(
            r["chunk_count"] for r in records
        ),
        "embedding_dimension": records[0][
            "embedding_dimension"
        ],
        "pooling_methods": list(matrices),
        "cache_hits_current_invocation": (
            embedder.cache_hits
        ),
        "generated_vectors_current_invocation": (
            embedder.generated_vectors
        ),
        "api_calls_current_invocation": (
            embedder.api_calls
        ),
        "current_invocation_seconds": (
            time.monotonic() - started
        ),
        "confirmatory_population_frozen": False,
    }

    write_json(destination / "audit.json", audit)

    print(json.dumps(audit, indent=2))
    print(f"Output: {destination}")


if __name__ == "__main__":
    main()
