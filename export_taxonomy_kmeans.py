#!/usr/bin/env python3

import json
from pathlib import Path

SOURCE = Path(
    "named-clusters/nomic-embed-text/"
    "kmeans-v2/granite4.1-3b"
)

CLUSTERS = Path(
    "clusters/nomic-embed-text/kmeans-v1"
)

OUTPUT = Path("metadata/research-taxonomy-kmeans.md")

if not SOURCE.is_dir():
    raise SystemExit(f"Missing source directory: {SOURCE}")

lines = []
total = 0


def add(text=""):
    lines.append(str(text))


def field(label, value):
    if value:
        add(f"**{label}:** {value}")
        add()


def terms(label, values):
    if values:
        field(label, "; ".join(map(str, values)))


add("# Research Taxonomy")
add()
add("## Computational Analysis of the Flyxion Corpus")
add()
add("December 2026")
add()
add(
    "This catalogue presents exploratory semantic partitions "
    "derived from Nomic embeddings and K-means clustering. "
    "Cluster interpretations were generated using Granite "
    "and subsequently subjected to editorial normalization."
)
add()
add(
    "The partitions at different resolutions are independent "
    "analytical views, not necessarily nested taxonomic levels. "
    "Generated descriptions and coherence assessments remain "
    "provisional interpretations rather than validated findings."
)
add()

for collection in ["abstracts", "concepts"]:

    heading = (
        "Manuscript Taxonomy"
        if collection == "abstracts"
        else "Conceptual Taxonomy"
    )

    add(f"# {heading}")
    add()

    resolutions = sorted(
        SOURCE.glob(f"{collection}-*"),
        key=lambda p: int(p.name.rsplit("-", 1)[1]),
    )

    for directory in resolutions:

        k = int(directory.name.rsplit("-", 1)[1])

        cluster_path = CLUSTERS / f"{collection}-{k}.json"

        cluster_data = json.loads(
            cluster_path.read_text()
        )

        memberships = {
            c["cluster"]: c
            for c in cluster_data["clusters"]
        }

        records = [
            json.loads(p.read_text())
            for p in directory.glob("*.json")
        ]

        records.sort(
            key=lambda r: (-r["size"], r["cluster"])
        )

        add(f"## Resolution: {k} clusters")
        add()

        field(
            "Silhouette score",
            f"{cluster_data['silhouette_score']:.6f}"
        )

        field("Named clusters", len(records))
        field("Total members", sum(r["size"] for r in records))

        for r in records:

            total += 1

            name = r.get("preferred_name", r["name"])
            original = r["name"]

            add(f"### {name}")
            add()

            field("Cluster identifier", r["cluster"])
            field("Population", r["size"])

            if name != original:
                field("Original generated name", original)

            field("Subtitle", r.get("subtitle"))

            if r.get("epistemic_review_required"):
                add(
                    "**Editorial caution:** This cluster "
                    "requires source-level epistemic review."
                )
                add()

            if r.get("description"):
                add(r["description"])
                add()

            field(
                "Unifying research question",
                r.get("unifying_question")
            )

            terms("Core concepts", r.get("core_concepts"))
            terms("Subthemes", r.get("subthemes"))
            terms("Formal frameworks", r.get("formal_frameworks"))

            field(
                "Model-assessed coherence",
                r.get("coherence")
            )

            field(
                "Heterogeneity",
                r.get("heterogeneity")
            )

            terms(
                "Alternative generated names",
                r.get("alternative_names")
            )

            membership = memberships.get(r["cluster"], {})
            representatives = membership.get(
                "representatives", []
            )

            if representatives:

                label = (
                    "Representative manuscripts"
                    if collection == "abstracts"
                    else "Representative concepts"
                )

                add(f"**{label}:**")
                add()

                for member in representatives:

                    text = member.get(
                        "title",
                        member.get("text", "")
                    )

                    if text:
                        add(f"- {text}")

                add()

            add("---")
            add()

        print(
            f"{collection:10s} | "
            f"k={k:3d} | "
            f"{len(records):3d} clusters exported"
        )

OUTPUT.parent.mkdir(parents=True, exist_ok=True)

OUTPUT.write_text(
    "\n".join(lines) + "\n",
    encoding="utf-8"
)

print()
print(f"Total clusters exported: {total}")
print(f"Output: {OUTPUT}")
print(f"Words: {len(' '.join(lines).split()):,}")
print(f"Bytes: {OUTPUT.stat().st_size:,}")
