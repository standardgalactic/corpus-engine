"""Pilot experiment in progressive epistemic reconstruction."""

import hashlib
import json
import random
import subprocess
import time
import urllib.request
from pathlib import Path

import jsonschema
from llama_cpp import Llama

from corpus_configuration import inventory_directory


VERSION = "epistemic-pilot-v1"

ENGINE = Path(__file__).resolve().parent
INVENTORY = inventory_directory()

EXPERIMENT = (
    ENGINE / "experiments"
    / "representational-sufficiency"
)

OUTPUT = (
    EXPERIMENT / "epistemic-reconstruction"
    / VERSION
)

MODEL = "granite4.1:3b"
BASE_URL = "http://localhost:11434"

SEED = 42
CONTEXT = 8192
OUTPUT_TOKENS = 2048
SAFETY_TOKENS = 256

STAGES = ("P0", "P1", "P2", "P3", "P4", "P5")
ARMS = ("independent", "sequential")

SCHEMA_PATH = (
    ENGINE / "schemas"
    / "epistemic-assessment-v1.json"
)

PROMPT_PATH = (
    ENGINE / "prompts"
    / "epistemic-assessment-v1.txt"
)

SCHEMA = json.loads(SCHEMA_PATH.read_text())
INSTRUCTIONS = PROMPT_PATH.read_text()

jsonschema.Draft202012Validator.check_schema(SCHEMA)
VALIDATOR = jsonschema.Draft202012Validator(SCHEMA)


def fingerprint(value):
    return hashlib.sha256(
        json.dumps(
            value,
            sort_keys=True,
            ensure_ascii=False,
        ).encode("utf-8")
    ).hexdigest()


def text_hash(text):
    return hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()


def file_hash(path):
    digest = hashlib.sha256()

    with path.open("rb") as f:
        for block in iter(
            lambda: f.read(1048576), b""
        ):
            digest.update(block)

    return digest.hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def read_jsonl(path):
    with path.open() as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def atomic_json(path, record):
    path.parent.mkdir(
        parents=True, exist_ok=True
    )

    temporary = path.with_suffix(".tmp")

    with temporary.open("w") as f:
        json.dump(
            record,
            f,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )
        f.write("\n")

    temporary.replace(path)


def request(endpoint, payload=None):
    if payload is None:
        req = urllib.request.Request(
            BASE_URL + endpoint
        )
    else:
        req = urllib.request.Request(
            BASE_URL + endpoint,
            data=json.dumps(payload).encode(),
            headers={
                "Content-Type": "application/json"
            },
            method="POST",
        )

    with urllib.request.urlopen(
        req, timeout=1800
    ) as response:
        return json.load(response)


# Resolve the exact installed model.

tags = request("/api/tags")

matches = [
    m for m in tags["models"]
    if m["name"] == MODEL
]

assert len(matches) == 1

model_digest = matches[0]["digest"]

ollama_version = request(
    "/api/version"
)["version"]

modelfile = subprocess.check_output(
    ["ollama", "show", MODEL, "--modelfile"],
    text=True,
)

model_paths = [
    line.removeprefix("FROM ").strip()
    for line in modelfile.splitlines()
    if line.startswith("FROM ")
]

assert len(model_paths) == 1

model_path = Path(model_paths[0])

assert model_path.is_file()

tokenizer = Llama(
    model_path=str(model_path),
    vocab_only=True,
    n_gpu_layers=0,
    verbose=False,
)

tokenizer_hash = file_hash(model_path)


def count_tokens(text):
    return len(
        tokenizer.tokenize(
            text.encode("utf-8"),
            add_bos=False,
            special=False,
        )
    )


# Load the established manuscript population.

population_path = (
    INVENTORY / "selected-manuscripts.json"
)

population = read_json(population_path)

assert len(population) == 456

selected_ids = {
    r["document_id"]
    for r in population
}

documents_path = (
    INVENTORY / "eligible-documents.jsonl"
)

documents = {
    r["id"]: r
    for r in read_jsonl(documents_path)
    if r["id"] in selected_ids
}

assert set(documents) == selected_ids


# Locate the previously generated hierarchical
# representations without assuming which inventory
# directory contains their output.

relative = (
    Path("representations")
    / "hierarchical-population-v1"
    / "192e0f320c52ae69"
    / "full"
    / "representations.jsonl"
)

candidates = [
    root / relative
    for root in (INVENTORY, EXPERIMENT)
    if (root / relative).is_file()
]

candidates = list({
    p.resolve() for p in candidates
})

assert len(candidates) == 1, candidates

hierarchical_path = candidates[0]

summaries = {}

for record in read_jsonl(hierarchical_path):
    if (
        record["condition"] == "I"
        and record["status"] == "ok"
        and record.get("text")
    ):
        doc = record["document_id"]

        assert doc not in summaries

        summaries[doc] = record["text"]


# Deterministic length-stratified pilot.
# Require an available hierarchical summary.

eligible = [
    r for r in population
    if r["document_id"] in summaries
]

eligible.sort(
    key=lambda r: (
        r["substantive_words"],
        r["document_id"],
    )
)

assert len(eligible) >= 10

rng = random.Random(SEED)

pilot = []

for i in range(10):
    start = i * len(eligible) // 10
    end = (i + 1) * len(eligible) // 10

    pilot.append(
        rng.choice(eligible[start:end])
    )

identity = {
    "version": VERSION,
    "model": MODEL,
    "model_digest": model_digest,
    "ollama_version": ollama_version,
    "tokenizer_sha256": tokenizer_hash,
    "schema_sha256": file_hash(SCHEMA_PATH),
    "prompt_sha256": file_hash(PROMPT_PATH),
    "population_sha256": file_hash(population_path),
    "documents_sha256": file_hash(documents_path),
    "hierarchical_sha256": file_hash(
        hierarchical_path
    ),
    "seed": SEED,
    "context": CONTEXT,
    "output_tokens": OUTPUT_TOKENS,
    "safety_tokens": SAFETY_TOKENS,
    "temperature": 0,
    "stages": list(STAGES),
    "arms": list(ARMS),
    "pilot_ids": [
        r["document_id"] for r in pilot
    ],
    "code_sha256": file_hash(
        Path(__file__)
    ),
}

run_identity = fingerprint(identity)

RUN = OUTPUT / run_identity[:16]
RUN.mkdir(parents=True, exist_ok=True)

atomic_json(
    RUN / "run-manifest.json",
    {
        **identity,
        "run_identity": run_identity,
    },
)

atomic_json(
    RUN / "pilot-manuscripts.json",
    pilot,
)

print("\nPILOT POPULATION")
print("=" * 78)

for record in pilot:
    print(
        f"{record['substantive_words']:>8} words | "
        f"{record['title']}"
    )


def make_evidence(doc_id):
    doc = documents[doc_id]

    components = [
        ("TITLE", doc["title"]),
        ("AUTHOR ABSTRACT", doc["abstract"]),
        ("INTRODUCTION", doc["introduction"]),
        ("CONCLUSION", doc["conclusion"]),
        (
            "GENERATED HIERARCHICAL SUMMARY",
            summaries[doc_id],
        ),
        ("FULL MANUSCRIPT BODY", doc["body"]),
    ]

    evidence = {}

    for i, stage in enumerate(STAGES):
        evidence[stage] = "\n\n".join(
            f"[{label}]\n{text}"
            for label, text in components[:i + 1]
        )

    return evidence


def make_prompt(evidence, previous):
    prior = (
        json.dumps(
            previous,
            ensure_ascii=False,
            separators=(",", ":"),
        )
        if previous is not None
        else "No previous assessment supplied."
    )

    return (
        INSTRUCTIONS
        + "\n\n[AVAILABLE MANUSCRIPT EVIDENCE]\n"
        + evidence
        + "\n\n[END MANUSCRIPT EVIDENCE]\n"
        + "\n[PREVIOUS ASSESSMENT]\n"
        + prior
        + "\n[END PREVIOUS ASSESSMENT]\n"
        + "\nProduce the JSON assessment now."
    )


def excerpt_audit(assessment, evidence):
    # Whitespace normalization permits harmless
    # formatting differences, but not paraphrases.

    normalized = " ".join(evidence.split())

    results = []

    for claim in assessment["claims"]:
        excerpt = claim["supporting_excerpt"]

        results.append({
            "proposition": claim["proposition"],
            "excerpt": excerpt,
            "status": (
                "missing"
                if not excerpt.strip()
                else (
                    "found"
                    if " ".join(excerpt.split())
                    in normalized
                    else "not_found"
                )
            ),
        })

    return results


def assess(doc_id, stage, arm, evidence, previous):
    prompt = make_prompt(
        evidence, previous
    )

    # Reserve space for schema and generation.
    # This is a conservative local estimate,
    # not proof of the server's exact tokenization.

    prompt_tokens = count_tokens(prompt)

    schema_tokens = count_tokens(
        json.dumps(SCHEMA)
    )

    estimated_total = (
        prompt_tokens
        + schema_tokens
        + OUTPUT_TOKENS
        + SAFETY_TOKENS
    )

    metadata = {
        "document_id": doc_id,
        "stage": stage,
        "arm": arm,
        "run_identity": run_identity,
        "evidence_sha256": text_hash(evidence),
        "prompt_sha256": text_hash(prompt),
        "previous_assessment_sha256": (
            fingerprint(previous)
            if previous is not None
            else None
        ),
        "prompt_tokens_estimated": prompt_tokens,
        "schema_tokens_estimated": schema_tokens,
        "total_context_estimated": estimated_total,
    }

    if estimated_total > CONTEXT:
        return {
            **metadata,
            "status": "context_budget_exceeded",
        }

    start = time.monotonic()

    try:
        response = request(
            "/api/generate",
            {
                "model": MODEL,
                "prompt": prompt,
                "format": SCHEMA,
                "stream": False,
                "keep_alive": "15m",
                "options": {
                    "temperature": 0,
                    "seed": SEED,
                    "num_ctx": CONTEXT,
                    "num_predict": OUTPUT_TOKENS,
                },
            },
        )

    except Exception as exc:
        return {
            **metadata,
            "status": "request_failed",
            "error": repr(exc),
        }

    raw = response.get("response", "")

    result = {
        **metadata,
        "raw_response": raw,
        "elapsed_seconds": (
            time.monotonic() - start
        ),
        "prompt_eval_count": response.get(
            "prompt_eval_count"
        ),
        "eval_count": response.get(
            "eval_count"
        ),
        "done_reason": response.get(
            "done_reason"
        ),
    }

    if response.get("done_reason") == "length":
        return {
            **result,
            "status": "generation_truncated",
        }

    try:
        assessment = json.loads(raw)

        VALIDATOR.validate(assessment)

    except (
        json.JSONDecodeError,
        jsonschema.ValidationError,
    ) as exc:
        return {
            **result,
            "status": "invalid_assessment",
            "error": str(exc),
        }

    return {
        **result,
        "status": "ok",
        "assessment": assessment,
        "excerpt_audit": excerpt_audit(
            assessment, evidence
        ),
    }


# Each manuscript and condition has its own
# immutable checkpoint within the run directory.

results = []

for record in pilot:
    doc_id = record["document_id"]

    print(
        "\nMANUSCRIPT:",
        record["title"],
        flush=True,
    )

    evidence = make_evidence(doc_id)

    previous = None
    sequential_available = True

    for stage in STAGES:

        # Require both arms to fit the same
        # cumulative evidence before proceeding.

        for arm in ARMS:
            path = (
                RUN / "assessments"
                / doc_id
                / f"{stage}-{arm}.json"
            )

            prior = (
                previous
                if arm == "sequential"
                else None
            )

            if path.exists():
                result = read_json(path)

                assert (
                    result["run_identity"]
                    == run_identity
                )

            elif (
                arm == "sequential"
                and not sequential_available
            ):
                result = {
                    "document_id": doc_id,
                    "stage": stage,
                    "arm": arm,
                    "run_identity": run_identity,
                    "status": "previous_stage_unavailable",
                }

                atomic_json(path, result)

            elif (
                stage == "P0"
                and arm == "sequential"
            ):
                independent = read_json(
                    path.with_name(
                        "P0-independent.json"
                    )
                )

                result = {
                    **independent,
                    "arm": "sequential",
                    "reused_initial_assessment": True,
                }

                atomic_json(path, result)

            else:
                result = assess(
                    doc_id,
                    stage,
                    arm,
                    evidence[stage],
                    prior,
                )

                atomic_json(path, result)

            results.append(result)

            if arm == "sequential":
                if result["status"] == "ok":
                    previous = result["assessment"]
                else:
                    sequential_available = False

            claims = len(
                result.get(
                    "assessment", {}
                ).get("claims", [])
            )

            print(
                f"  {stage} {arm:<12} "
                f"{result['status']:<30} "
                f"claims={claims}",
                flush=True,
            )


# Summarize feasibility and literal excerpt support.

summary = {}

for stage in STAGES:
    summary[stage] = {}

    for arm in ARMS:
        subset = [
            r for r in results
            if r["stage"] == stage
            and r["arm"] == arm
        ]

        valid = [
            r for r in subset
            if r["status"] == "ok"
        ]

        statuses = {}

        for r in subset:
            status = r["status"]
            statuses[status] = (
                statuses.get(status, 0) + 1
            )

        excerpts = [
            e
            for r in valid
            for e in r["excerpt_audit"]
        ]

        found = sum(
            e["status"] == "found"
            for e in excerpts
        )

        summary[stage][arm] = {
            "documents": len(subset),
            "valid_assessments": len(valid),
            "statuses": statuses,
            "claims": len(excerpts),
            "excerpts_found": found,
            "excerpt_match_fraction": (
                found / len(excerpts)
                if excerpts else None
            ),
        }

atomic_json(
    RUN / "pilot-summary.json",
    summary,
)

print("\nPILOT SUMMARY")
print("=" * 78)

print(json.dumps(summary, indent=2))

print("\nOutput:", RUN)
