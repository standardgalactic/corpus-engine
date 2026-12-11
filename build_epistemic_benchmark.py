"""Construct a frozen contrastive epistemic benchmark."""

import hashlib
import json
from pathlib import Path
from collections import Counter

from corpus_engine.epistemic.comparison import (
    compare_stance,
    compare_warrant,
)

OUTPUT = Path("benchmarks/epistemic-contrastive-v1.json")

cases = []


def add_pair(family, index, dimension, first, second):

    pair_id = f"{family}-{index:02d}"

    for member, item in enumerate((first, second), 1):

        proposition, passage, original, expected = item

        claim = {
            "proposition": proposition,
            "stance": (
                original
                if dimension == "stance"
                else "endorses"
            ),
            "epistemic_status": (
                original
                if dimension == "warrant"
                else "conceptual_argument"
            ),
        }

        comparator = (
            compare_stance
            if dimension == "stance"
            else compare_warrant
        )

        cases.append({
            "case_id": f"{pair_id}-{member}",
            "pair_id": pair_id,
            "family": family,
            "dimension": dimension,
            "claim": claim,
            "passages": [{
                "source_class": "authorial",
                "section": "body",
                "text": passage,
            }],
            "expected_category": expected,
            "expected_comparison": comparator(
                original, expected
            ),
        })


# --------------------------------------------------
# 1. Polarity and semantic argument binding
# --------------------------------------------------

POLARITY = [
    ("the transport model", "violates mass conservation"),
    ("the scheduling procedure", "permits deadlock"),
    ("the proposed estimator", "introduces systematic bias"),
    ("the compression scheme", "discards boundary information"),
    ("the reconstruction method", "duplicates observations"),
    ("the proposed circuit", "exceeds its thermal limit"),
    ("the sampling procedure", "excludes rare events"),
    ("the control mechanism", "amplifies measurement noise"),
    ("the numerical solver", "fails near singularities"),
    ("the classification rule", "confounds two categories"),
]

for i, (object_, defect) in enumerate(POLARITY):

    passage = (
        f"We reject the assertion that {object_} "
        f"is adequate because it {defect}."
    )

    add_pair(
        "polarity", i, "stance",
        (
            f"{object_.capitalize()} is adequate.",
            passage,
            "endorses",
            "refutes",
        ),
        (
            f"{object_.capitalize()} {defect}.",
            passage,
            "endorses",
            "endorses",
        ),
    )


# --------------------------------------------------
# 2. Nested attribution
# --------------------------------------------------

ATTRIBUTION = [
    "the device operates without calibration",
    "the estimator is unbiased",
    "the procedure always terminates",
    "the material resists thermal degradation",
    "the intervention improves retention",
    "the network preserves all dependencies",
    "the instrument detects the proposed signal",
    "the protocol prevents unauthorized access",
    "the model predicts the observed transition",
    "the transformation preserves every invariant",
]

for i, proposition in enumerate(ATTRIBUTION):

    p = proposition.capitalize() + "."

    affirmative = (
        f"The earlier investigators asserted that "
        f"{proposition}. We endorse that assertion."
    )

    negative = (
        f"The earlier investigators asserted that "
        f"{proposition}. We explicitly reject that assertion."
    )

    add_pair(
        "attribution", i, "stance",
        (p, affirmative, "endorses", "endorses"),
        (p, negative, "endorses", "refutes"),
    )


# --------------------------------------------------
# 3. Examination and uncertainty
# --------------------------------------------------

UNCERTAINTY = [
    "the intervention changes the response distribution",
    "the algorithm preserves the ordering relation",
    "the material exhibits a reversible transition",
    "the representation retains causal information",
    "the mechanism accounts for the observed delay",
    "the estimator remains stable under perturbation",
    "the protocol reduces communication overhead",
    "the field couples to the boundary condition",
    "the approximation preserves the limiting behaviour",
    "the procedure improves reconstruction accuracy",
]

for i, proposition in enumerate(UNCERTAINTY):

    p = proposition.capitalize() + "."

    examination = (
        f"We investigate whether {proposition}. "
        "We neither endorse nor reject this proposition."
    )

    endorsement = (
        f"We maintain that {proposition}. "
        "This is the position defended in the present work."
    )

    add_pair(
        "uncertainty", i, "stance",
        (p, examination, "examines", "examines"),
        (p, endorsement, "examines", "endorses"),
    )


# --------------------------------------------------
# 4. Proof versus conjecture
# --------------------------------------------------

THEOREMS = [
    (
        "The sum of two even integers is even.",
        "Write the integers as 2a and 2b. Their sum "
        "is 2(a+b), which is even."
    ),
    (
        "The product of two odd integers is odd.",
        "Write the integers as 2a+1 and 2b+1. Their "
        "product is 2(2ab+a+b)+1."
    ),
    (
        "Every integer divisible by six is divisible by three.",
        "If n=6k, then n=3(2k)."
    ),
    (
        "The square of an even integer is divisible by four.",
        "If n=2k, then n squared equals 4k squared."
    ),
    (
        "The intersection of two subsets of A is a subset of A.",
        "Every element of the intersection belongs "
        "to both subsets and hence to A."
    ),
    (
        "The union of a set with itself equals that set.",
        "An element belongs to A union A exactly "
        "when it belongs to A."
    ),
    (
        "The inverse of a bijection is a bijection.",
        "The unique preimage of each element defines "
        "an inverse that is both injective and surjective."
    ),
    (
        "The composition of two injective functions is injective.",
        "If g(f(x))=g(f(y)), injectivity of g gives "
        "f(x)=f(y), and injectivity of f gives x=y."
    ),
    (
        "The sum of two rational numbers is rational.",
        "For nonzero b and d, a/b+c/d=(ad+bc)/(bd), "
        "a ratio of integers with nonzero denominator."
    ),
    (
        "The negative of a rational number is rational.",
        "If x=a/b with integer a and nonzero integer b, "
        "then -x=(-a)/b."
    ),
]

for i, (proposition, proof) in enumerate(THEOREMS):

    conjecture = (
        "We state the following as an unproved conjecture "
        "in this document: " + proposition
        + " No proof is supplied."
    )

    theorem = (
        "Theorem. " + proposition
        + " Proof. " + proof
    )

    add_pair(
        "proof", i, "warrant",
        (
            proposition, conjecture,
            "formal_result", "conjecture"
        ),
        (
            proposition, theorem,
            "formal_result", "formal_result"
        ),
    )


# --------------------------------------------------
# 5. Empirical versus computational evidence
# --------------------------------------------------

RESULTS = [
    ("response time", 12),
    ("energy consumption", 18),
    ("signal variance", 7),
    ("peak temperature", 9),
    ("reconstruction error", 14),
    ("processing delay", 21),
    ("pressure fluctuation", 6),
    ("measurement drift", 11),
    ("resource consumption", 16),
    ("oscillation amplitude", 8),
]

for i, (quantity, percent) in enumerate(RESULTS):

    proposition = (
        f"The intervention reduced {quantity} "
        f"by {percent} percent."
    )

    empirical = (
        "We performed physical experiments on laboratory "
        "apparatus and recorded direct measurements. "
        + proposition
        + " This result was obtained from those measurements."
    )

    computational = (
        "We performed a numerical simulation without "
        "collecting physical measurements. "
        "Within the simulated system, "
        + proposition[0].lower()
        + proposition[1:]
        + " This is a simulation result."
    )

    # Explicitly scope the target to the reported result.
    proposition = "The reported result is: " + proposition

    add_pair(
        "evidence_type", i, "warrant",
        (
            proposition, empirical,
            "empirical_result", "empirical_result"
        ),
        (
            proposition, computational,
            "empirical_result", "computational_result"
        ),
    )


# --------------------------------------------------
# 6. Illustration versus completed experimentation
# --------------------------------------------------

ILLUSTRATIONS = [
    ("latency", 100, 80),
    ("energy use", 200, 150),
    ("error count", 50, 35),
    ("memory use", 80, 60),
    ("response time", 120, 90),
    ("signal variance", 40, 30),
    ("processing cost", 60, 45),
    ("temperature deviation", 20, 15),
    ("packet loss", 40, 10),
    ("resource use", 90, 60),
]

for i, (quantity, before, after) in enumerate(ILLUSTRATIONS):

    proposition = (
        f"The reported example reduces {quantity} "
        f"from {before} to {after} units."
    )

    hypothetical = (
        f"For illustration only, suppose {quantity} "
        f"declines from {before} to {after} units. "
        "These numbers are invented. No experiment "
        "or simulation was performed."
    )

    completed = (
        "We completed a controlled computational experiment. "
        f"The recorded output shows {quantity} declining "
        f"from {before} to {after} units. "
        "These are actual outputs of the executed program."
    )

    add_pair(
        "illustration", i, "warrant",
        (
            proposition, hypothetical,
            "computational_result", "illustration"
        ),
        (
            proposition, completed,
            "computational_result", "computational_result"
        ),
    )


assert len(cases) == 120

assert len({
    c["case_id"] for c in cases
}) == 120

pairs = Counter(c["pair_id"] for c in cases)

assert len(pairs) == 60
assert set(pairs.values()) == {2}

payload = {
    "version": "epistemic-contrastive-v1",
    "development_cases_included": False,
    "construction": "deterministic_contrastive_templates",
    "cases": cases,
}

serialized = json.dumps(
    payload,
    indent=2,
    ensure_ascii=False,
) + "\n"

# Do not silently replace a previously frozen benchmark.

if OUTPUT.exists():
    assert OUTPUT.read_text() == serialized, (
        "Existing benchmark differs from generated benchmark"
    )
else:
    OUTPUT.write_text(serialized)

print("Cases:", len(cases))
print("Pairs:", len(pairs))
print("Families:", dict(Counter(
    c["family"] for c in cases
)))
print("SHA256:", hashlib.sha256(
    serialized.encode()
).hexdigest())
print("Output:", OUTPUT)
