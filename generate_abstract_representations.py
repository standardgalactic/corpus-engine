#!/usr/bin/env python3

import argparse
import hashlib
import json

from collections import Counter

from corpus_configuration import inventory_directory

from corpus_engine.generation import (
    CachedGenerator,
    fingerprint,
)

from corpus_engine.tokenization import (
    GGUFTokenizer,
    resolve_ollama_model,
)

from corpus_engine.chunking import matched_excerpt


PROMPT_VERSION = "abstract-compression-v1"

PROMPT = """Summarize the following research abstract
in approximately 40 to 60 words.

Preserve its central claims, research question,
methodological approach, and epistemic stance.

Distinguish claims the author endorses from claims
the author merely examines, questions, or refutes.

Do not introduce information absent from the abstract.
Do not strengthen tentative conclusions.
Preserve uncertainty and important qualifications.

Return only the summary paragraph, without a heading,
keywords, commentary, or introductory remarks.

ABSTRACT:

{abstract}

SUMMARY:
"""


def sha256(text):
    return hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()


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

    tokenizer_digest = tokenizer.fingerprint()

    generator = CachedGenerator(
        args.model,
        root / "generation-cache" / PROMPT_VERSION,
    )

    output = (
        root / "representations"
        / PROMPT_VERSION
        / (
            f"pilot-{args.limit}"
            if args.limit is not None
            else "full"
        )
    )

    output.mkdir(
        parents=True,
        exist_ok=True,
    )

    counts = Counter()
    processed = set()

    temporary = output / "representations.jsonl.tmp"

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

            abstract = document["abstract"]

            original_tokens = tokenizer.count(
                abstract
            )

            prompt = PROMPT.format(
                abstract=abstract
            )

            common = {
                "document_id": document_id,
                "leakage_group_id":
                    population[document_id][
                        "leakage_group_id"
                    ],
                "source_sections": ["abstract"],
                "source_section_sha256": {
                    "abstract": sha256(abstract)
                },
                "source_tokens": original_tokens,
                "tokenizer_model": args.model,
                "tokenizer_model_sha256":
                    tokenizer_digest,
                "prompt_version": PROMPT_VERSION,
            }

            if tokenizer.count(prompt) + 512 + 64 > 8192:

                c = {
                    **common,
                    "condition": "C",
                    "operation": "generative_compression",
                    "status": "context_budget_exceeded",
                    "text": None,
                    "token_count": None,
                }

                d = {
                    **common,
                    "condition": "D",
                    "operation": "matched_excerpt",
                    "status": "parent_unavailable",
                    "text": None,
                    "token_count": None,
                }

            else:

                generated = generator.generate(
                    prompt,
                    num_predict=512,
                    num_ctx=8192,
                    seed=42,
                )

                summary = generated["text"]

                summary_tokens = tokenizer.count(
                    summary
                )

                if generated["done_reason"] == "length":
                    status = "generation_truncated"
                elif summary_tokens >= original_tokens:
                    status = "not_compressed"
                else:
                    status = "ok"

                c = {
                    **common,
                    "condition": "C",
                    "operation": "generative_compression",
                    "status": status,
                    "text": summary,
                    "token_count": summary_tokens,
                    "word_count": len(summary.split()),
                    "compression_ratio":
                        summary_tokens / original_tokens,
                    "model": args.model,
                    "model_digest":
                        generator.model_digest,
                    "ollama_version":
                        generator.ollama_version,
                    "prompt_sha256": sha256(prompt),
                    "generation_cache_key":
                        generated["cache_key"],
                    "generation_options":
                        generated["identity"]["options"],
                    "elapsed_seconds":
                        generated["elapsed_seconds"],
                    "done_reason":
                        generated["done_reason"],
                }

                if status == "ok":

                    excerpt = matched_excerpt(
                        tokenizer,
                        abstract,
                        summary_tokens,
                        position="start",
                    )

                    d = {
                        **common,
                        "condition": "D",
                        "operation": "matched_excerpt",
                        **excerpt,
                    }

                    d["token_count"] = (
                        tokenizer.count(d["text"])
                        if d.get("text") is not None
                        else None
                    )

                else:

                    d = {
                        **common,
                        "condition": "D",
                        "operation": "matched_excerpt",
                        "status": "parent_unavailable",
                        "text": None,
                        "token_count": None,
                    }

            c["text_sha256"] = (
                sha256(c["text"])
                if c.get("text") is not None
                else None
            )

            c["representation_id"] = fingerprint(c)

            d["length_matched_to"] = (
                c["representation_id"]
            )

            d["text_sha256"] = (
                sha256(d["text"])
                if d.get("text") is not None
                else None
            )

            d["representation_id"] = fingerprint(d)

            for record in (c, d):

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
                f"C={c['status']} D={d['status']} "
                f"{document['title'][:70]}",
                flush=True,
            )

    if processed != set(population):
        raise RuntimeError(
            "Incomplete selected population"
        )

    temporary.replace(
        output / "representations.jsonl"
    )

    audit = {
        "inventory": root.name,
        "prompt_version": PROMPT_VERSION,
        "prompt_template_sha256": sha256(PROMPT),
        "documents_processed": len(processed),
        "representations": sum(counts.values()),
        "model": args.model,
        "model_digest": generator.model_digest,
        "tokenizer_model_sha256": tokenizer_digest,
        "ollama_version": generator.ollama_version,
        "counts": {
            f"{condition}:{status}": count
            for (condition, status), count
            in sorted(counts.items())
        },
        "confirmatory_population_frozen": False,
    }

    (output / "audit.json").write_text(
        json.dumps(audit, indent=2) + "\n",
        encoding="utf-8",
    )

    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
