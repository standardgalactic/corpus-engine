"""Construct proposition-conditioned provenance diagnostics."""

import json
import hashlib
from pathlib import Path

OUTPUT = Path(
    "benchmarks/proposition-conditioned-provenance-v1.json"
)

P = "present"
A = "absent"
U = "unspecified"

PROPERTIES = (
    "computational_provenance",
    "physical_provenance",
    "actual_execution",
    "hypothetical_construction",
)

cases = []

SYSTEMS = [
    "thermal regulation system",
    "water filtration apparatus",
    "robotic actuator",
    "electrical storage system",
    "optical sensor",
    "ventilation system",
    "mechanical transmission",
    "fluid circulation apparatus",
    "acoustic measurement system",
    "chemical processing apparatus",
]


def add_pair(family, index, passage, targets):

    pair_id = f"{family}-{index:02d}"

    for number, target in enumerate(targets, 1):

        proposition, properties, category = target

        cases.append({
            "case_id": f"{pair_id}-{number}",
            "pair_id": pair_id,
            "family": family,
            "claim": {
                "proposition": proposition,
                "stance": "endorses",
                "epistemic_status": "indeterminate",
                "supporting_excerpt": "",
            },
            "passages": [{
                "source_class": "authorial",
                "section": "body",
                "text": passage,
            }],
            "expected_properties": dict(
                zip(PROPERTIES, properties)
            ),
            "expected_category": category,
        })


for i, system in enumerate(SYSTEMS):

    x = 10 + i
    y = 30 + i

    # Mixed provenance: both procedures occurred,
    # but different results originate from each.

    add_pair(
        "mixed_provenance",
        i,
        (
            f"We physically tested the {system}. "
            f"Direct measurements showed a reduction "
            f"of {x} percent. Separately, an executed "
            f"computer simulation predicted a reduction "
            f"of {y} percent. The simulation prediction "
            f"was not a physical measurement."
        ),
        [
            (
                f"The measured reduction was {x} percent.",
                (A, P, P, A),
                "empirical_result",
            ),
            (
                f"The simulated reduction was {y} percent.",
                (P, A, P, A),
                "computational_result",
            ),
        ],
    )

    # Negation: a physical experiment occurred,
    # but the proposed simulation did not.

    add_pair(
        "negated_execution",
        i,
        (
            f"We completed a physical experiment on "
            f"the {system} and measured a reduction "
            f"of {x} percent. We did not execute the "
            f"proposed computer simulation. No "
            f"simulation result was obtained."
        ),
        [
            (
                f"The physical experiment measured "
                f"a reduction of {x} percent.",
                (A, P, P, A),
                "empirical_result",
            ),
            (
                "A result was obtained from the "
                "proposed simulation.",
                (A, A, A, U),
                "unresolved",
            ),
        ],
    )

    # Prospective research: completed computation
    # versus future physical verification.

    add_pair(
        "prospective_research",
        i,
        (
            f"We executed a numerical simulation "
            f"of the {system}. Its recorded output "
            f"showed a reduction of {x} percent. "
            f"A physical experiment to measure the "
            f"same reduction is planned for future "
            f"work and has not yet been performed."
        ),
        [
            (
                f"The simulation produced a reduction "
                f"of {x} percent.",
                (P, A, P, A),
                "computational_result",
            ),
            (
                "The planned physical experiment "
                "produced a measured reduction.",
                (A, A, A, U),
                "unresolved",
            ),
        ],
    )

    # Hypothetical construction: invented numbers
    # versus outputs of an actual computation.

    add_pair(
        "hypothetical_construction",
        i,
        (
            f"To explain the {system}, we introduce "
            f"an invented example with a reduction "
            f"of {x} percent. This example was not "
            f"obtained from any experiment or "
            f"executed program. Separately, we ran "
            f"a computer program whose recorded "
            f"output showed a reduction of {y} percent."
        ),
        [
            (
                f"The illustrative reduction was "
                f"{x} percent.",
                (A, A, A, P),
                "illustration",
            ),
            (
                f"The executed program produced a "
                f"reduction of {y} percent.",
                (P, A, P, A),
                "computational_result",
            ),
        ],
    )

    # External attribution: both results are reported,
    # but only one was produced by the current authors.

    add_pair(
        "external_attribution",
        i,
        (
            f"Previous investigators reported direct "
            f"physical measurements of the {system}, "
            f"showing a reduction of {x} percent. "
            f"We did not reproduce their physical "
            f"experiment. Our own executed numerical "
            f"simulation produced a reduction "
            f"of {y} percent."
        ),
        [
            (
                f"Previous investigators reported a "
                f"physically measured reduction of "
                f"{x} percent.",
                (A, P, P, A),
                "empirical_result",
            ),
            (
                f"The current authors obtained a "
                f"simulated reduction of {y} percent.",
                (P, A, P, A),
                "computational_result",
            ),
        ],
    )

    # Incomplete evidence: known computational
    # provenance versus genuinely unspecified provenance.

    add_pair(
        "incomplete_evidence",
        i,
        (
            f"An executed computer program modelling "
            f"the {system} produced a recorded reduction "
            f"of {x} percent. A separate reduction "
            f"of {y} percent is also mentioned in "
            f"the documentation, but its source and "
            f"method of production are unspecified."
        ),
        [
            (
                f"The computer program produced a "
                f"reduction of {x} percent.",
                (P, A, P, A),
                "computational_result",
            ),
            (
                f"The separately documented reduction "
                f"was {y} percent.",
                (U, U, U, U),
                "unresolved",
            ),
        ],
    )


assert len(cases) == 120
assert len({c["case_id"] for c in cases}) == 120

benchmark = {
    "version": "proposition-conditioned-provenance-v1",
    "author": "Flyxion",
    "status": "synthetic_challenge_benchmark",
    "property_reference_policy": (
        "Target-specific reported provenance, "
        "not independent verification of historical events."
    ),
    "cases": cases,
}

OUTPUT.parent.mkdir(parents=True, exist_ok=True)

assert not OUTPUT.exists(), (
    "Benchmark already exists; refusing to overwrite."
)

OUTPUT.write_text(
    json.dumps(
        benchmark,
        indent=2,
        ensure_ascii=False,
    ) + "\n"
)

print("Cases:", len(cases))
print("Pairs:", len(cases) // 2)
print("SHA256:", hashlib.sha256(
    OUTPUT.read_bytes()
).hexdigest())
print("Output:", OUTPUT)
