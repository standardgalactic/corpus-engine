#!/usr/bin/env python3

from pathlib import Path


path = Path("consolidate_manuscript_families.py")

source = path.read_text(encoding="utf-8")


def replace_once(source, old, new):

    if source.count(old) != 1:
        raise RuntimeError(
            f"Expected exactly one occurrence of:\n{old}"
        )

    return source.replace(old, new, 1)


old_guard = '''# Guard against silently incorporating additional
# relationships from a subsequent analytical run.

assert len(candidates) == 8, (
    "Candidate population has changed; review required."
)'''


new_guard = '''# Reconcile current candidates against persistent decisions.

ledger_path = ROOT.parent / "family-decision-ledger.json"

ledger = json.loads(
    ledger_path.read_text(encoding="utf-8")
)["decisions"]


def relationship_key(a, b):

    return hashlib.sha256(
        "\\\\n".join(sorted([a, b])).encode("utf-8")
    ).hexdigest()


current_candidates = {}

for pair in candidates:

    key = relationship_key(
        pair["family_a"],
        pair["family_b"],
    )

    if key in current_candidates:
        raise ValueError(
            f"Duplicate candidate relationship: {key}"
        )

    current_candidates[key] = pair


valid_decisions = {
    "group_for_leakage_prevention",
    "keep_separate",
}

unresolved = [
    {
        **pair,
        "relationship_id": key,
        "review_status": "pending",
    }
    for key, pair in current_candidates.items()
    if (
        key not in ledger
        or ledger[key].get("decision") not in valid_decisions
    )
]

write_json(
    "unresolved-family-relationships.json",
    unresolved,
)

if unresolved:
    raise RuntimeError(
        f"{len(unresolved)} relationships require review. "
        "Consolidation has not been performed."
    )
'''


source = replace_once(
    source,
    old_guard,
    new_guard,
)


start = source.index("decisions = []")

end = source.index(
    "components = defaultdict(list)",
    start,
)


new_decision_logic = '''decisions = []

for key, historical in sorted(ledger.items()):

    a = historical["family_a"]
    b = historical["family_b"]

    if key != relationship_key(a, b):
        raise ValueError(
            f"Invalid ledger relationship identifier: {key}"
        )

    if a not in parent or b not in parent:
        continue

    decision = historical["decision"]

    if decision not in valid_decisions:
        raise ValueError(
            f"Unsupported historical decision: {decision}"
        )

    if decision == "group_for_leakage_prevention":
        union(a, b)

    evidence = current_candidates.get(key)

    if evidence is None:
        evidence = historical["historical_evidence"]

    decisions.append({
        **evidence,
        "relationship_id": key,
        "decision": decision,
        "decision_status": historical["decision_status"],
        "manuscript_identity_verified": False,
        "rationale": historical["rationale"],
        "decision_origin": historical["origin"],
        "current_candidate_detected": (
            key in current_candidates
        ),
    })


'''


source = (
    source[:start]
    + new_decision_logic
    + source[end:]
)


source = replace_once(
    source,
    '"registry_version": "1.0-provisional",',
    '"registry_version": "1.1-provisional",',
)


source = replace_once(
    source,
    '    "candidate_relationships": len(candidates),',
    '''    "candidate_relationships": len(candidates),
    "historical_decisions": len(ledger),
    "active_decisions": len(decisions),
    "unresolved_candidate_relationships": len(unresolved),
    "applied_leakage_grouping_decisions": sum(
        d["decision"] == "group_for_leakage_prevention"
        for d in decisions
    ),
    "retained_historical_grouping_decisions": sum(
        d["decision"] == "group_for_leakage_prevention"
        and not d["current_candidate_detected"]
        for d in decisions
    ),''',
)


compile(source, str(path), "exec")

temporary = path.with_suffix(".py.tmp")

temporary.write_text(
    source,
    encoding="utf-8",
)

temporary.replace(path)

print(f"Updated {path}")
