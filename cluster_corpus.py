#!/usr/bin/env python3

import json
from pathlib import Path

import numpy as np
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score

SOURCE = Path("embeddings/nomic-embed-text/v1")
DEST = Path("clusters/nomic-embed-text/v1")
DEST.mkdir(parents=True, exist_ok=True)

RESOLUTIONS = {
    "abstracts": [10, 20, 30, 50],
    "concepts": [25, 50, 100, 200],
}


def cluster_collection(name):

    records = json.loads(
        (SOURCE / f"{name}.json").read_text()
    )

    vectors = np.load(
        SOURCE / f"{name}.npy"
    )

    print(f"\nCOLLECTION: {name}")
    print(f"Shape: {vectors.shape}")

    for k in RESOLUTIONS[name]:

        model = AgglomerativeClustering(
            n_clusters=k,
            metric="cosine",
            linkage="average",
        )

        labels = model.fit_predict(vectors)

        score = silhouette_score(
            vectors,
            labels,
            metric="cosine",
        )

        clusters = []

        for label in range(k):

            indices = np.flatnonzero(
                labels == label
            )

            members = vectors[indices]

            centroid = members.mean(axis=0)
            centroid /= np.linalg.norm(centroid)

            similarities = members @ centroid

            order = indices[
                np.argsort(-similarities)
            ]

            clusters.append({
                "cluster": label,
                "size": len(indices),
                "representatives": [
                    records[i]
                    for i in order[:10]
                ],
                "members": [
                    records[i]
                    for i in order
                ],
            })

        clusters.sort(
            key=lambda c: c["size"],
            reverse=True,
        )

        result = {
            "collection": name,
            "cluster_count": k,
            "silhouette_score": float(score),
            "clusters": clusters,
        }

        target = DEST / f"{name}-{k}.json"

        target.write_text(
            json.dumps(
                result,
                ensure_ascii=False,
                indent=2,
            )
        )

        print(
            f"\nClusters: {k} "
            f"Silhouette: {score:.4f}"
        )

        for c in clusters[:15]:

            representative = c[
                "representatives"
            ][0]

            title = representative.get(
                "title",
                representative["text"],
            )

            print(
                f'{c["size"]:4d}  {title}'
            )


for collection in RESOLUTIONS:
    cluster_collection(collection)
