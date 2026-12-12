#!/usr/bin/env python3

import hashlib
import json
import time
import urllib.request
from pathlib import Path

BASE = Path(
    "experiments/representational-sufficiency/"
    "epistemic-reconstruction"
)

EXTRACTION = (
    BASE / "natural-proposition-extraction-v1"
    / "e8fa4b8053bb0974"
)

SOURCE = (
    BASE / "natural-manuscript-registry-v1"
    / "ab968099f75fb0b8"
)

REGRESSION = (
    EXTRACTION / "contextual-integrity-v1"
    / "known-regression.json"
)

POSITIVE_ID = (
    "3402fcf71efee3d5a898b52b759a5aa0a"
    "139bacec2f9a5f0b5ce8f9607909ad7"
)

NEGATIVE_ID = (
    "c76b3e1dafa99363d77193238c7640b8f"
    "43c6a524f4fb4f98fc9befdffb534a7"
)

MODELS = [
    "granite4.1:3b",
    "granite4.1:8b",
]

LABELS = [
    "supported",
    "partially_supported",
    "overgeneralized",
    "contradicted",
    "undetermined",
]

SCHEMA = {
    "type": "object",
    "properties": {
        "judgement": {
            "type": "string",
            "enum": LABELS,
        }
    },
    "required": ["judgement"],
    "additionalProperties": False,
}

OPTIONS = {
    "temperature": 0,
    "seed": 42,
    "num_ctx": 8192,
    "num_predict": 128,
}

INSTRUCTIONS = """
Assess whether the supplied documentary evidence warrants
the target proposition.

Assess the proposition against the supplied evidence only.
Do not use external historical or scientific knowledge.

Preserve negation, quantification, attribution, modality
and the scope of each assertion.

Do not reconstruct missing grammatical subjects or assume
that an incomplete sentence is an affirmative assertion.

A proposition is:

supported:
    The evidence warrants the proposition as stated.

partially_supported:
    The evidence warrants some but not all of its content.

overgeneralized:
    The proposition exceeds the scope or strength of the
    evidence.

contradicted:
    The evidence warrants an incompatible proposition.

undetermined:
    The evidence is insufficient to establish support
    or contradiction.

Return only the requested JSON object.
""".strip()


def load(path):
    return json.loads(path.read_text())


def fingerprint(value):
    return hashlib.sha256(
        json.dumps(
            value,
            sort_keys=True,
            ensure_ascii=True,
        ).encode("utf-8")
    ).hexdigest()


def save(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(
            value, indent=2, ensure_ascii=True
        ) + "\n"
    )
    tmp.replace(path)


def request(endpoint, payload=None):
    data = None

    if payload is not None:
        data = json.dumps(payload).encode("utf-8")

    req = urllib.request.Request(
        "http://localhost:11434" + endpoint,
        data=data,
        headers={"Content-Type": "application/json"},
    )

    with urllib.request.urlopen(req, timeout=1800) as r:
        return json.load(r)


regression = load(REGRESSION)

assert regression["proposition_id"] == POSITIVE_ID

documents = {
    d["document_id"]: d
    for d in load(SOURCE / "manuscripts.json")
}

propositions = {
    p["proposition_id"]: p
    for p in load(
        EXTRACTION / "full/proposition-registry.json"
    )
}

targets = {
    "affirmative": propositions[POSITIVE_ID],
    "negative": propositions[NEGATIVE_ID],
}

document = documents[regression["document_id"]]

assert len(regression["origins"]) == 1

conditions = {
    "S0": "",
    "S1": regression["source_excerpt"],
    "S2": regression["origins"][0]["text"],
    "S3": regression["sentence_context"],
    "S4": document["sections"]["abstract"]["text"],
}

tags = request("/api/tags")["models"]

digests = {
    m["name"]: m["digest"]
    for m in tags
}

identity = {
    "version": "natural-regression-v1",
    "models": {
        model: digests[model]
        for model in MODELS
    },
    "ollama_version": request("/api/version"),
    "options": OPTIONS,
    "schema": SCHEMA,
    "instructions": INSTRUCTIONS,
    "targets": {
        name: {
            "id": p["proposition_id"],
            "proposition": p["proposition"],
        }
        for name, p in targets.items()
    },
    "evidence_hashes": {
        name: fingerprint(text)
        for name, text in conditions.items()
    },
    "code_sha256": hashlib.sha256(
        Path(__file__).read_bytes()
    ).hexdigest(),
}

run_id = fingerprint(identity)[:16]

OUTPUT = BASE / "natural-regression-v1" / run_id
OUTPUT.mkdir(parents=True, exist_ok=True)

save(OUTPUT / "run-manifest.json", identity)
save(OUTPUT / "evidence-conditions.json", conditions)

results = []

for model in MODELS:
    for target_name, target in targets.items():
        for condition, evidence in conditions.items():

            prompt = (
                INSTRUCTIONS
                + "\n\nTARGET PROPOSITION:\n"
                + target["proposition"]
                + "\n\nDOCUMENTARY EVIDENCE:\n"
                + (evidence or "[No evidence supplied]")
            )

            key = fingerprint({
                "run_id": run_id,
                "model": model,
                "target": target_name,
                "condition": condition,
            })

            checkpoint = OUTPUT / (key + ".json")

            if checkpoint.exists():
                record = load(checkpoint)

                if record.get("status") == "ok":
                    results.append(record)
                    continue

            started = time.monotonic()

            record = {
                "run_id": run_id,
                "model": model,
                "target": target_name,
                "proposition_id": target["proposition_id"],
                "condition": condition,
                "prompt_sha256": fingerprint(prompt),
                "evidence_sha256": fingerprint(evidence),
                "evidence_words": len(evidence.split()),
            }

            try:
                response = request("/api/generate", {
                    "model": model,
                    "prompt": prompt,
                    "format": SCHEMA,
                    "options": OPTIONS,
                    "stream": False,
                    "keep_alive": "15m",
                })

                record["raw_response"] = response

                parsed = json.loads(response["response"])

                judgement = parsed["judgement"]

                if (
                    set(parsed) != {"judgement"}
                    or judgement not in LABELS
                    or response.get("done_reason") == "length"
                ):
                    raise ValueError("Invalid response")

                record.update({
                    "status": "ok",
                    "judgement": judgement,
                    "prompt_eval_count":
                        response.get("prompt_eval_count"),
                    "eval_count":
                        response.get("eval_count"),
                })

            except Exception as exc:
                record.update({
                    "status": "failed",
                    "error": repr(exc),
                })

            record["elapsed_seconds"] = (
                time.monotonic() - started
            )

            save(checkpoint, record)
            results.append(record)

            print(
                model,
                target_name,
                condition,
                record.get("judgement", record["status"]),
                flush=True,
            )

save(OUTPUT / "results.json", results)

print("\nRESULT MATRIX\n")

print(
    "Model".ljust(20),
    "Target".ljust(14),
    *[c.ljust(23) for c in conditions]
)

for model in MODELS:
    for target in targets:

        row = {
            r["condition"]: r.get(
                "judgement", r["status"]
            )
            for r in results
            if r["model"] == model
            and r["target"] == target
        }

        print(
            model.ljust(20),
            target.ljust(14),
            *[
                row.get(c, "missing").ljust(23)
                for c in conditions
            ]
        )

print("\nOutput:", OUTPUT)
