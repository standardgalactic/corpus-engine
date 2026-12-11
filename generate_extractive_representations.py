#!/usr/bin/env python3

import argparse
import hashlib
import json
import random

from collections import Counter
from pathlib import Path

from corpus_configuration import inventory_directory

from corpus_engine.tokenization import (
    GGUFTokenizer,
    resolve_ollama_model,
)

from corpus_engine.chunking import matched_excerpt


SEEDS = [42, 137, 271, 577, 997]

POLICY_VERSION = "1.0-development"


def sha256(text):
    return hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()


def random_excerpt(
    tokenizer,
    text,
    target,
    seed,
    document_id,
):
    tokens = tokenizer.encode(text)

    if len(tokens) < target:
        return {
            "status": "unavailable",
            "available_tokens": len(tokens),
            "target_tokens": target,
        }

    derived_seed = int(
        sha256(f"{seed}:{document_id}"),
        16,
    )

    rng = random.Random(derived_seed)

    start = rng.randint(
        0,
        len(tokens) - target,
    )

    end = start + target

    result = {
        "target_tokens": target,
        "token_start": start,
        "token_end": end,
        "random_seed": seed,
    }

    try:
        excerpt = tokenizer.decode(
            tokens[start:end]
        )
    except UnicodeDecodeError:
        result["status"] = (
            "invalid_unicode_boundary"
        )
        return result

    actual = tokenizer.count(excerpt)

    result.update({
        "text": excerpt,
        "actual_tokens": actual,
        "status": (
            "ok"
            if actual == target
            else "tokenization_mismatch"
        ),
    })

    return result


def representations(tokenizer, document):
    title = document["title"]
    abstract = document["abstract"]
    introduction = document["introduction"]
    conclusion = document["conclusion"]
    body = document["body"]

    target = tokenizer.count(abstract)

    direct = [
        ("A", title, ["title"]),
        ("B", abstract, ["abstract"]),
        (
            "G",
            abstract + "\n\n" + introduction,
            ["abstract", "introduction"],
        ),
        (
            "H",
            abstract + "\n\n" + introduction
            + "\n\n" + conclusion,
            ["abstract", "introduction", "conclusion"],
        ),
    ]

    for condition, text, sections in direct:
        yield {
            "condition": condition,
            "operation": "direct_extraction",
            "source_sections": sections,
            "text": text,
            "status": "ok",
        }

    for condition, text, section, position in [
        ("E", introduction, "introduction", "start"),
        ("F", conclusion, "conclusion", "end"),
    ]:
        result = matched_excerpt(
            tokenizer,
            text,
            target,
            position,
        )

        yield {
            "condition": condition,
            "operation": "matched_excerpt",
            "source_sections": [section],
            **result,
        }

    for seed in SEEDS:
        yield {
            "condition": "J1",
            "operation": "random_body_excerpt",
            "source_sections": ["body"],
            **random_excerpt(
                tokenizer,
                body,
                target,
                seed,
                document["id"],
            ),
        }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        default="granite4.1:3b",
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
    )

    args = parser.parse_args()

    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")

    root = inventory_directory()

    selected = json.loads(
        (root / "selected-manuscripts.json")
        .read_text(encoding="utf-8")
    )

    if args.limit is not None:
        selected = selected[:args.limit]

    population = {
        r["document_id"]: r
        for r in selected
    }

    tokenizer = GGUFTokenizer(
        resolve_ollama_model(args.model)
    )

    fingerprint = tokenizer.fingerprint()

    output = root / "representations" / "extractive-v1"

    if args.limit is not None:
        output = output / f"pilot-{args.limit}"
    else:
        output = output / "full"

    output.mkdir(
        parents=True,
        exist_ok=True,
    )

    destination = output / "representations.jsonl"
    temporary = output / "representations.jsonl.tmp"

    counts = Counter()
    processed = set()

    with (
        root / "eligible-documents.jsonl"
    ).open(encoding="utf-8") as source, \
        temporary.open("w", encoding="utf-8") as sink:

        for line in source:
            document = json.loads(line)
            document_id = document["id"]

            if document_id not in population:
                continue

            if document_id in processed:
                raise RuntimeError(
                    f"Duplicate document: {document_id}"
                )

            for representation in representations(
                tokenizer,
                document,
            ):
                text = representation.get("text")

                record = {
                    "document_id": document_id,
                    "leakage_group_id":
                        population[document_id][
                            "leakage_group_id"
                        ],
                    "policy_version": POLICY_VERSION,
                    "tokenizer_model": args.model,
                    "tokenizer_model_sha256":
                        fingerprint,
                    **representation,
                }

                record["token_count"] = (
                    tokenizer.count(text)
                    if text is not None
                    else None
                )

                record["text_sha256"] = (
                    sha256(text)
                    if text is not None
                    else None
                )

                record["source_section_sha256"] = {
                    section: sha256(document[section])
                    for section in
                    record["source_sections"]
                }

                record["representation_id"] = sha256(
                    json.dumps(
                        record,
                        sort_keys=True,
                        ensure_ascii=False,
                    )
                )

                sink.write(
                    json.dumps(
                        record,
                        ensure_ascii=False,
                    ) + "\n"
                )

                counts[
                    (
                        record["condition"],
                        record["status"],
                    )
                ] += 1

            processed.add(document_id)

            print(
                f"{len(processed)}/{len(population)} "
                f"{document['title'][:80]}",
                flush=True,
            )

    if processed != set(population):
        raise RuntimeError(
            "Selected population not fully processed"
        )

    temporary.replace(destination)

    audit = {
        "policy_version": POLICY_VERSION,
        "inventory": root.name,
        "documents_processed": len(processed),
        "tokenizer_model": args.model,
        "tokenizer_model_sha256": fingerprint,
        "random_seeds": SEEDS,
        "representations": sum(counts.values()),
        "counts": {
            f"{condition}:{status}": count
            for (condition, status), count
            in sorted(counts.items())
        },
        "generative_inference_performed": False,
        "confirmatory_population_frozen": False,
    }

    (output / "audit.json").write_text(
        json.dumps(audit, indent=2) + "\n",
        encoding="utf-8",
    )

    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
