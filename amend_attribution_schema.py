"""Remove redundant generative status from evidence attribution."""

from pathlib import Path

source = Path("attribute_epistemic_evidence.py")
target = Path("attribute_epistemic_evidence_v2.py")

text = source.read_text()


def replace_once(old, new):
    global text

    count = text.count(old)

    if count != 1:
        raise RuntimeError(
            f"Expected exactly one occurrence, found {count}:\n{old}"
        )

    text = text.replace(old, new, 1)


# 1. Establish a distinct experimental version.

replace_once(
    '"version": "evidence-attribution-v1"',
    '"version": "evidence-attribution-v2"',
)


# 2. Remove the redundant field from the required properties.

replace_once(
    '''        "required": [
            "attributions",
            "assessment",
        ],''',
    '''        "required": ["attributions"],''',
)


# 3. Remove the assessment property from the schema.

replace_once(
    '''            "assessment": {
                "type": "string",
                "enum": [
                    "evidence_selected",
                    "insufficient_evidence",
                ],
            },
''',
    '',
)


# 4. Revise the attribution prompt.

replace_once(
    '''If no passage provides useful evidence, return
an empty attribution array and insufficient_evidence.''',
    '''If no passage provides useful evidence, return
an empty attributions array.

Return only the attributions property.
Do not generate an overall assessment or status field.''',
)


# 5. Remove the redundant consistency check.

replace_once(
    '''        if bool(selected) != (
            result["assessment"]
            == "evidence_selected"
        ):
            raise ValueError(
                "Inconsistent attribution status"
            )
''',
    '',
)


# 6. Compute the selection status deterministically.

replace_once(
    '''        "assessment": result["assessment"],''',
    '''        "assessment": (
            "evidence_selected"
            if attributions
            else "insufficient_evidence"
        ),
        "assessment_status_origin": "deterministic",''',
)


# Validate Python syntax before writing.

compile(text, str(target), "exec")

target.write_text(text)

print("Original preserved:", source)
print("Revised script:", target)
print("Syntax validation: passed")
