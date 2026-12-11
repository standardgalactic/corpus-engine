#!/usr/bin/env python3

"""Resumable population-wide hierarchical summarization."""

import argparse
import hashlib
import json
import random
import time
import traceback

from collections import Counter
from pathlib import Path

from corpus_configuration import inventory_directory

from corpus_engine.generation import (
    CachedGenerator,
    fingerprint,
)

from corpus_engine.tokenization import (
    GGUFTokenizer,
    resolve_ollama_model,
)

from corpus_engine.hierarchical import (
    HierarchicalSummarizer,
    HierarchicalConfig,
)


VERSION = "hierarchical-population-v1"

SEEDS = [42, 137, 271, 577, 997]

MATCH_TOLERANCE = 0.05

MAX_MATCH_ATTEMPTS = 4

GUIDANCE_TOKENS = 768


def sha256(text):
    return hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()


def atomic_json(path, record):
    temporary = path.with_suffix(".tmp")

    temporary.write_text(
        json.dumps(
            record,
            indent=2,
            ensure_ascii=False,
        ) + "\n",
        encoding="utf-8",
    )

    temporary.replace(path)


def source_text(document):
    return "\n\n".join([
        "INTRODUCTION\n" + document["introduction"],
        "BODY\n" + document["body"],
        "CONCLUSION\n" + document["conclusion"],
    ])


def introduction_guidance(tokenizer, introduction):
    tokens = tokenizer.encode(introduction)

    end = min(len(tokens), GUIDANCE_TOKENS)

    while end > 0:
        try:
            excerpt = tokenizer.decode(tokens[:end])
            break
        except UnicodeDecodeError:
            end -= 1
    else:
        raise RuntimeError(
            "Cannot decode introduction guidance"
        )

    guidance = (
        "Use the following introduction excerpt "
        "to identify the document's central research "
        "question and argumentative priorities. "
        "Use the intermediate representation to "
        "support the summary. Do not treat claims "
        "mentioned in the introduction as established "
        "findings unless supported by the document.\n\n"
        "INTRODUCTION GUIDANCE:\n"
        + excerpt
    )

    return guidance, {
        "source_tokens": len(tokens),
        "retained_source_tokens": end,
        "guidance_tokens": tokenizer.count(guidance),
        "truncated": end < len(tokens),
        "text_sha256": sha256(excerpt),
    }


def matched_synthesis(
    engine,
    intermediate,
    target_tokens,
    stage,
):
    if target_tokens <= 0:
        raise ValueError("Invalid target token count")

    attempts = []
    candidates = []
    attempted_targets = set()

    requested = target_tokens

    # Fixed ceiling relative to the actual target,
    # not the progressively adjusted prompt target.
    generation_ceiling = (
        (5 * target_tokens + 3) // 4 + 64
    )

    for attempt in range(1, MAX_MATCH_ATTEMPTS + 1):

        if requested in attempted_targets:
            break

        attempted_targets.add(requested)

        target = (
            f"Approximately {requested} tokens. "
            "Produce a complete, concise summary. "
            "Do not pad with repetition."
        )

        try:
            result = engine.synthesize(
                intermediate,
                target=target,
                guidance="",
                output_tokens=generation_ceiling,
                allow_expansion=False,
                stage=f"{stage}-attempt-{attempt}",
            )

        except RuntimeError as exc:
            attempts.append({
                "attempt": attempt,
                "requested_tokens": requested,
                "status": "generation_error",
                "error": str(exc),
                "generation_ceiling": generation_ceiling,
            })

            # A truncated output exceeded the ceiling.
            # Request a shorter response on the next attempt.
            requested = max(1, round(requested * 0.7))

            continue

        actual = result["token_count"]

        error = abs(actual - target_tokens)

        relative_error = error / target_tokens

        candidate = {
            **result,
            "attempt": attempt,
            "requested_tokens": requested,
            "target_tokens": target_tokens,
            "absolute_token_error": error,
            "relative_token_error": relative_error,
        }

        candidates.append(candidate)

        attempts.append({
            "attempt": attempt,
            "requested_tokens": requested,
            "actual_tokens": actual,
            "absolute_token_error": error,
            "relative_token_error": relative_error,
            "text_sha256": sha256(result["text"]),
            "trace": result["trace"],
        })

        if error == 0:
            break

        if relative_error <= MATCH_TOLERANCE:
            break

        # Compensate for the observed length error.
        # Limit the adjustment to avoid unstable targets.
        correction = target_tokens / max(actual, 1)

        correction = min(
            2.0,
            max(0.5, correction),
        )

        next_requested = max(
            1,
            round(requested * correction),
        )

        if next_requested == requested:
            next_requested += (
                1 if actual < target_tokens else -1
            )

        requested = max(1, next_requested)

    if not candidates:
        return {
            "status": "generation_failed",
            "text": None,
            "token_count": None,
            "target_tokens": target_tokens,
            "attempts": attempts,
        }

    best = min(
        candidates,
        key=lambda r: (
            r["absolute_token_error"],
            r["attempt"],
        ),
    )

    if best["absolute_token_error"] == 0:
        status = "ok_exact"

    elif best["relative_token_error"] <= MATCH_TOLERANCE:
        status = "ok_approximate"

    else:
        status = "length_mismatch"

    return {
        **best,
        "status": status,
        "attempts": attempts,
    }


def random_excerpt(
    tokenizer,
    text,
    target_tokens,
    seed,
    document_id,
):
    tokens = tokenizer.encode(text)

    common = {
        "random_seed": seed,
        "target_tokens": target_tokens,
        "available_tokens": len(tokens),
    }

    if len(tokens) < target_tokens:
        return {
            **common,
            "status": "unavailable",
            "text": None,
            "token_count": None,
        }

    derived_seed = int(
        sha256(f"{seed}:{document_id}"),
        16,
    )

    rng = random.Random(derived_seed)

    start = rng.randint(
        0,
        len(tokens) - target_tokens,
    )

    end = start + target_tokens

    common.update({
        "token_start": start,
        "token_end": end,
    })

    try:
        excerpt = tokenizer.decode(tokens[start:end])

    except UnicodeDecodeError:
        return {
            **common,
            "status": "invalid_unicode_boundary",
            "text": None,
            "token_count": None,
        }

    actual = tokenizer.count(excerpt)

    return {
        **common,
        "status": (
            "ok_exact"
            if actual == target_tokens
            else "tokenization_mismatch"
        ),
        "text": excerpt,
        "token_count": actual,
    }


def representation(common, condition, operation, result):
    record = {
        **common,
        "condition": condition,
        "operation": operation,
        **result,
    }

    record["text_sha256"] = (
        sha256(record["text"])
        if record.get("text") is not None
        else None
    )

    identity = {
        key: value
        for key, value in record.items()
        if key not in {
            "elapsed_seconds",
            "trace",
            "attempts",
        }
    }

    record["representation_id"] = fingerprint(identity)

    return record


def unavailable(status, target_tokens=None, **extra):
    return {
        "status": status,
        "text": None,
        "token_count": None,
        "target_tokens": target_tokens,
        **extra,
    }


def process_document(
    document,
    selection,
    engine,
    tokenizer,
    run_identity,
):
    started = time.monotonic()

    document_id = document["id"]

    text = source_text(document)

    common = {
        "document_id": document_id,
        "leakage_group_id": selection["leakage_group_id"],
        "policy_version": VERSION,
        "run_identity": run_identity,
        "source_text_sha256": sha256(text),
        "source_section_sha256": {
            section: sha256(document[section])
            for section in [
                "abstract",
                "introduction",
                "body",
                "conclusion",
            ]
        },
    }

    guidance, guidance_metadata = introduction_guidance(
        tokenizer,
        document["introduction"],
    )

    intermediate = engine.reduce_document(
        text,
        reserved_guidance_tokens=max(
            1024,
            tokenizer.count(guidance) + 64,
        ),
    )

    digest = intermediate["intermediate_text"]

    common["intermediate_sha256"] = sha256(digest)

    records = []

    # I: introduction-guided extended summary.

    try:
        guided = engine.synthesize(
            digest,
            target="400 to 600 words",
            guidance=guidance,
            stage="I-guided",
        )

        guided.update({
            "status": "ok",
            "guidance": guidance_metadata,
            "within_requested_word_range": (
                400 <= guided["word_count"] <= 600
            ),
        })

    except RuntimeError as exc:
        guided = unavailable(
            "generation_failed",
            error=str(exc),
        )

    record_i = representation(
        common,
        "I",
        "introduction_guided_synthesis",
        guided,
    )

    records.append(record_i)

    # I2: unguided synthesis matched to I.

    if guided["status"] == "ok":

        target = guided["token_count"]

        unguided = matched_synthesis(
            engine,
            digest,
            target,
            stage="I2-unguided",
        )

        unguided["length_matched_to"] = (
            record_i["representation_id"]
        )

    else:

        target = None

        unguided = unavailable(
            "parent_unavailable"
        )

    records.append(
        representation(
            common,
            "I2",
            "unguided_matched_synthesis",
            unguided,
        )
    )

    # J2: five independent seeded body excerpts.

    for seed in SEEDS:

        if target is None:

            excerpt = unavailable(
                "parent_unavailable",
                random_seed=seed,
            )

        else:

            excerpt = random_excerpt(
                tokenizer,
                document["body"],
                target,
                seed,
                document_id,
            )

        excerpt["length_matched_to"] = (
            record_i["representation_id"]
        )

        records.append(
            representation(
                common,
                "J2",
                "random_body_excerpt",
                excerpt,
            )
        )

    # K: unguided full-document synthesis
    # matched to the author-written abstract.

    abstract_tokens = tokenizer.count(
        document["abstract"]
    )

    compressed = matched_synthesis(
        engine,
        digest,
        abstract_tokens,
        stage="K-abstract-length",
    )

    compressed["length_matched_to_condition"] = "B"

    records.append(
        representation(
            common,
            "K",
            "abstract_length_fulltext_synthesis",
            compressed,
        )
    )

    assert len(records) == 8

    assert len({
        r["representation_id"]
        for r in records
    }) == 8

    return {
        "document_id": document_id,
        "title": document["title"],
        "run_identity": run_identity,
        "intermediate": intermediate,
        "representations": records,
        "inference_trace": list(engine.trace),
        "elapsed_seconds": time.monotonic() - started,
        "status": "completed",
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

    parser.add_argument(
        "--retry-failed",
        action="store_true",
    )

    args = parser.parse_args()

    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")

    root = inventory_directory()

    selected = json.loads(
        (root / "selected-manuscripts.json").read_text()
    )

    if args.limit is not None:
        selected = selected[:args.limit]

    population = {
        r["document_id"]: r
        for r in selected
    }

    if len(population) != len(selected):
        raise RuntimeError("Duplicate selected document IDs")

    tokenizer = GGUFTokenizer(
        resolve_ollama_model(args.model)
    )

    generator = CachedGenerator(
        args.model,
        root / "generation-cache" / "hierarchical-v1",
    )

    config = HierarchicalConfig()

    engine = HierarchicalSummarizer(
        tokenizer,
        generator,
        config,
    )

    from dataclasses import asdict
    import corpus_engine.hierarchical as hierarchical
    import corpus_engine.generation as generation

    def file_digest(path):
        return hashlib.sha256(
            Path(path).read_bytes()
        ).hexdigest()

    manifest = {
        "policy_version": VERSION,
        "model": args.model,
        "model_digest": generator.model_digest,
        "tokenizer_sha256": tokenizer.fingerprint(),
        "ollama_version": generator.ollama_version,
        "configuration": asdict(config),
        "runner_sha256": file_digest(__file__),
        "hierarchical_engine_sha256":
            file_digest(hierarchical.__file__),
        "generation_engine_sha256":
            file_digest(generation.__file__),
        "matching_tolerance": MATCH_TOLERANCE,
        "matching_generation_policy": {
            "adaptive_expansion": False,
            "ceiling_multiplier": 1.25,
            "ceiling_additive_tokens": 64,
            "truncation_target_multiplier": 0.7,
        },
        "maximum_matching_attempts": MAX_MATCH_ATTEMPTS,
        "guidance_tokens": GUIDANCE_TOKENS,
        "random_seeds": SEEDS,
    }

    run_identity = fingerprint(manifest)

    output = (
        root / "representations"
        / VERSION
        / run_identity[:16]
    )

    completed = output / "completed"
    failures = output / "failures"

    completed.mkdir(parents=True, exist_ok=True)
    failures.mkdir(parents=True, exist_ok=True)

    atomic_json(
        output / "run-manifest.json",
        {
            **manifest,
            "run_identity": run_identity,
        },
    )

    seen = set()

    started = time.monotonic()

    with (root / "eligible-documents.jsonl").open() as f:

        for line in f:

            document = json.loads(line)

            document_id = document["id"]

            if document_id not in population:
                continue

            if document_id in seen:
                raise RuntimeError(
                    f"Duplicate source document {document_id}"
                )

            seen.add(document_id)

            destination = completed / f"{document_id}.json"
            failure_path = failures / f"{document_id}.json"

            prefix = f"{len(seen)}/{len(population)}"

            if destination.exists():

                cached = json.loads(
                    destination.read_text()
                )

                if (
                    cached["run_identity"] != run_identity
                    or cached["document_id"] != document_id
                    or len(cached["representations"]) != 8
                    or cached["intermediate"]["source_sha256"]
                    != sha256(source_text(document))
                ):
                    raise RuntimeError(
                        f"Invalid cached manuscript {document_id}"
                    )

                print(
                    f"{prefix} cached "
                    f"{document['title'][:65]}",
                    flush=True,
                )

                continue

            if failure_path.exists() and not args.retry_failed:
                print(
                    f"{prefix} previous failure "
                    f"{document['title'][:65]}",
                    flush=True,
                )
                continue

            print(
                f"{prefix} processing "
                f"{document['title'][:65]}",
                flush=True,
            )

            try:

                record = process_document(
                    document,
                    population[document_id],
                    engine,
                    tokenizer,
                    run_identity,
                )

                atomic_json(destination, record)

                failure_path.unlink(missing_ok=True)

                statuses = Counter(
                    f"{r['condition']}:{r['status']}"
                    for r in record["representations"]
                )

                print(
                    f"  completed in "
                    f"{record['elapsed_seconds']:.1f}s "
                    f"{dict(statuses)}",
                    flush=True,
                )

            except KeyboardInterrupt:
                raise

            except Exception as exc:

                atomic_json(
                    failure_path,
                    {
                        "document_id": document_id,
                        "title": document["title"],
                        "run_identity": run_identity,
                        "status": "failed",
                        "error": str(exc),
                        "traceback": traceback.format_exc(),
                        "inference_trace": list(engine.trace),
                    },
                )

                print(
                    f"  FAILED: {exc}",
                    flush=True,
                )

    if seen != set(population):
        raise RuntimeError(
            "Not all selected manuscripts were found"
        )

    # Assemble only the population requested by this invocation.

    label = (
        f"pilot-{args.limit}"
        if args.limit is not None
        else "full"
    )

    assembled = output / label

    assembled.mkdir(parents=True, exist_ok=True)

    counts = Counter()

    successful_documents = 0
    failed_documents = 0
    inference_attempts = 0
    recorded_processing_seconds = 0.0

    temporary = assembled / "representations.jsonl.tmp"

    with temporary.open("w", encoding="utf-8") as sink:

        for document_id in population:

            path = completed / f"{document_id}.json"

            if not path.exists():
                failed_documents += 1
                continue

            record = json.loads(path.read_text())

            successful_documents += 1

            inference_attempts += len(
                record["inference_trace"]
            )

            recorded_processing_seconds += (
                record["elapsed_seconds"]
            )

            for r in record["representations"]:

                sink.write(
                    json.dumps(
                        r,
                        ensure_ascii=False,
                    ) + "\n"
                )

                counts[
                    f"{r['condition']}:{r['status']}"
                ] += 1

    temporary.replace(
        assembled / "representations.jsonl"
    )

    audit = {
        "run_identity": run_identity,
        "inventory": root.name,
        "population_size": len(population),
        "population_sha256": fingerprint(selected),
        "completed_documents": successful_documents,
        "failed_documents": failed_documents,
        "expected_representations": 8 * len(population),
        "assembled_representations": sum(counts.values()),
        "recorded_inference_attempts": inference_attempts,
        "recorded_processing_seconds":
            recorded_processing_seconds,
        "current_invocation_seconds":
            time.monotonic() - started,
        "counts": dict(sorted(counts.items())),
        "confirmatory_population_frozen": False,
    }

    atomic_json(assembled / "audit.json", audit)

    print(json.dumps(audit, indent=2))

    print("Output:", assembled)


if __name__ == "__main__":
    main()
