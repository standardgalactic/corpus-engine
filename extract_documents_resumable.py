#!/usr/bin/env python3

import argparse
import hashlib
import json
import subprocess
import sys
import time

from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from extract_documents import inventory, PARSER_VERSION


ENGINE = Path(__file__).resolve().parent
CORPUS = Path.home() / "flyxion-corpus"

ROOT = (
    ENGINE
    / "experiments"
    / "representational-sufficiency"
)

WORKER = ENGINE / "extract_document_worker.py"


def atomic_json(path, record):
    temporary = path.with_suffix(".tmp")

    temporary.write_text(
        json.dumps(
            record,
            ensure_ascii=False,
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )

    temporary.replace(path)


def parser_fingerprint():
    digest = hashlib.sha256()

    for path in [
        ENGINE / "extract_documents.py",
        WORKER,
    ]:
        digest.update(path.read_bytes())

    import pylatexenc

    digest.update(
        pylatexenc.__version__.encode()
    )

    digest.update(sys.version.encode())

    return digest.hexdigest()[:16]


def process_file(
    file_hash,
    record,
    cache,
    failures,
    timeout,
    retry_failed,
):
    destination = cache / f"{file_hash}.json"
    failure_path = failures / f"{file_hash}.json"

    if destination.exists():
        try:
            result = json.loads(
                destination.read_text(
                    encoding="utf-8"
                )
            )

            if (
                result["file_sha256"] == file_hash
                and result["parser_version"]
                == PARSER_VERSION
                and isinstance(
                    result["documents"], list
                )
            ):
                return "cached", 0.0

        except Exception:
            pass

        destination.unlink()

    if failure_path.exists() and not retry_failed:
        return "previous_failure", 0.0

    started = time.monotonic()

    command = [
        sys.executable,
        str(WORKER),
        "--source",
        str(record["path"]),
        "--sha256",
        file_hash,
        "--output",
        str(destination),
    ]

    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=timeout,
        )

        if result.returncode != 0:
            raise RuntimeError(
                result.stderr[-4000:]
                or f"Exit status {result.returncode}"
            )

        if not destination.exists():
            raise RuntimeError(
                "Worker produced no cache record"
            )

        failure_path.unlink(missing_ok=True)

        return (
            "completed",
            time.monotonic() - started,
        )

    except subprocess.TimeoutExpired:
        status = "timeout"
        error = f"Exceeded {timeout} seconds"

    except Exception as exception:
        status = "error"
        error = str(exception)

    elapsed = time.monotonic() - started

    atomic_json(failure_path, {
        "file_sha256": file_hash,
        "paths": record["paths"],
        "status": status,
        "error": error,
        "timeout_seconds": timeout,
        "elapsed_seconds": elapsed,
        "parser_version": PARSER_VERSION,
    })

    destination.with_suffix(".tmp").unlink(
        missing_ok=True
    )

    return status, elapsed


def assemble(files, cache, failures, output):
    documents = {}
    errors = []
    successful_files = 0

    for file_hash, record in files.items():
        destination = cache / f"{file_hash}.json"

        if not destination.exists():
            failure = failures / f"{file_hash}.json"

            if failure.exists():
                error = json.loads(
                    failure.read_text(
                        encoding="utf-8"
                    )
                )

                error["paths"] = record["paths"]
                errors.append(error)

            continue

        result = json.loads(
            destination.read_text(
                encoding="utf-8"
            )
        )

        successful_files += 1

        for document in result["documents"]:
            identifier = document["id"]

            provenance = {
                "file_sha256": file_hash,
                "paths": record["paths"],
                "source_start_line":
                    document["source_start_line"],
                "source_end_line":
                    document["source_end_line"],
            }

            if identifier in documents:
                previous = documents[identifier]

                previous["paths"] = sorted(set(
                    previous["paths"]
                    + record["paths"]
                ))

                previous["source_provenance"].append(
                    provenance
                )

            else:
                document["paths"] = record["paths"]

                document["source_provenance"] = [
                    provenance
                ]

                documents[identifier] = document

    records = list(documents.values())

    abstracted = [
        r for r in records
        if r["abstract"]
    ]

    eligible = [
        r for r in records
        if r["structurally_eligible"]
    ]

    reasons = Counter(
        reason
        for r in records
        for reason in r["exclusion_reasons"]
    )

    abstracted_reasons = Counter(
        reason
        for r in abstracted
        for reason in r["exclusion_reasons"]
    )

    failure_types = Counter(
        error["status"]
        for error in errors
    )

    summary = {
        "parser_version": PARSER_VERSION,
        "parser_fingerprint": parser_fingerprint(),
        "distinct_source_files": len(files),
        "successfully_parsed_files": successful_files,
        "unparsed_source_files":
            len(files) - successful_files,
        "extracted_document_records": len(records),
        "abstract_bearing_records": len(abstracted),
        "structurally_eligible_records": len(eligible),
        "provisional_eligible_families": len({
            r["provisional_family_id"]
            for r in eligible
        }),
        "exclusion_reasons_all": dict(reasons),
        "exclusion_reasons_abstracted":
            dict(abstracted_reasons),
        "extraction_failures": dict(failure_types),
        "family_identification_verified": False,
        "confirmatory_sample_selected": False,
    }

    output.mkdir(parents=True, exist_ok=True)

    for name, collection in [
        ("documents.jsonl", records),
        ("eligible-documents.jsonl", eligible),
        ("extraction-errors.jsonl", errors),
    ]:
        destination = output / name
        temporary = destination.with_suffix(".tmp")

        with temporary.open(
            "w",
            encoding="utf-8",
        ) as stream:
            for record in collection:
                stream.write(
                    json.dumps(
                        record,
                        ensure_ascii=False,
                    ) + "\n"
                )

        temporary.replace(destination)

    atomic_json(
        output / "eligibility-audit.json",
        summary,
    )

    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--corpus",
        type=Path,
        default=CORPUS,
    )

    parser.add_argument(
        "--timeout",
        type=int,
        default=30,
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--retry-failed",
        action="store_true",
    )

    parser.add_argument(
        "--assemble-only",
        action="store_true",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "inventory-v2",
        help="Destination directory for assembled extraction inventory",
    )

    args = parser.parse_args()

    if not args.corpus.is_dir():
        raise RuntimeError("Corpus directory missing")

    if args.timeout < 1 or args.workers < 1:
        raise ValueError(
            "Timeout and worker count must be positive"
        )

    fingerprint = parser_fingerprint()

    cache = ROOT / "extraction-cache" / fingerprint
    failures = ROOT / "extraction-failures" / fingerprint
    output = args.output.expanduser().resolve()

    cache.mkdir(parents=True, exist_ok=True)
    failures.mkdir(parents=True, exist_ok=True)

    files = inventory(args.corpus)

    print(f"Distinct source files: {len(files):,}")
    print(f"Parser fingerprint: {fingerprint}")
    print(f"Workers: {args.workers}")
    print(f"Timeout: {args.timeout} seconds")

    counts = Counter()
    started = time.monotonic()

    if not args.assemble_only:

        with ThreadPoolExecutor(
            max_workers=args.workers
        ) as executor:

            futures = {
                executor.submit(
                    process_file,
                    file_hash,
                    record,
                    cache,
                    failures,
                    args.timeout,
                    args.retry_failed,
                ): record

                for file_hash, record in files.items()
            }

            for index, future in enumerate(
                as_completed(futures),
                1,
            ):
                record = futures[future]

                status, elapsed = future.result()

                counts[status] += 1

                print(
                    f"[{index:,}/{len(files):,}] "
                    f"{status.upper()} "
                    f"({elapsed:.2f}s) "
                    f"{record['paths'][0]}",
                    flush=True,
                )

        print("\nExecution statistics:")

        for status, count in counts.items():
            print(f"  {status}: {count:,}")

    print("\nAssembling persistent inventory")

    assemble(
        files,
        cache,
        failures,
        output,
    )

    elapsed = time.monotonic() - started

    print(f"\nElapsed: {elapsed / 60:.2f} minutes")
    print(f"Output: {output}")


if __name__ == "__main__":
    main()
