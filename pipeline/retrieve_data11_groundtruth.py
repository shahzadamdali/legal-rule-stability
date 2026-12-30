
import json
import sqlite3
import numpy as np

from pathlib import Path
from sklearn.metrics.pairwise import cosine_similarity


# ============================================================
# CONFIGURATION
# ============================================================

INPUT_FILE = "retrieval_results11_gt_reference.jsonl"

OUTPUT_RUN1 = "retrieval_results11_gt_singlerun.jsonl"
OUTPUT_UNION = "retrieval_results11_gt_union.jsonl"
OUTPUT_CONSENSUS = "retrieval_results11_gt_consensus.jsonl"

CACHE_DB_FILE = "embedding_cache.db"

THRESHOLD = 0.80

# Number of distinct runs required for consensus
CONSENSUS_RUNS = 3


# ============================================================
# LOAD EMBEDDING DATABASE
# ============================================================

print("Opening embedding database...")

db = sqlite3.connect(
    f"file:{CACHE_DB_FILE}?mode=ro",
    uri=True
)


def get_embedding(name):

    cursor = db.execute(
        """
        SELECT vector
        FROM embeddings
        WHERE name = ?
        """,
        (name,)
    )

    row = cursor.fetchone()

    if row is None:

        raise RuntimeError(
            f"Missing embedding for entity: {name}"
        )

    return np.frombuffer(
        row[0],
        dtype=np.float32
    ).copy()


# ============================================================
# SEMANTIC CLUSTERING
# ============================================================

def cluster_entities(runs):

    """
    Groups semantically equivalent entities across runs.

    Constraints:
    1. Cosine similarity must be >= THRESHOLD.
    2. A cluster cannot contain two entities from the same run.
    3. Every cross-cluster pair must satisfy the threshold
       before two clusters can merge.

    This uses complete-link clustering to reduce chaining.
    """

    occurrences = []

    # --------------------------------------------------------
    # Collect unique entities within each run
    # --------------------------------------------------------

    for run_index, run_data in enumerate(runs):

        seen = set()

        for entity in run_data.get("entities", []):

            name = entity.get("name")

            if not isinstance(name, str) or not name.strip():
                continue

            name = name.strip()

            # Avoid counting duplicates within one run
            if name in seen:
                continue

            seen.add(name)

            occurrences.append({

                "run": run_index,

                "entity": entity,

                "name": name,

            })

    if not occurrences:
        return []

    # --------------------------------------------------------
    # Retrieve existing embeddings
    # --------------------------------------------------------

    vectors = np.asarray(
        [
            get_embedding(item["name"])
            for item in occurrences
        ],
        dtype=np.float32
    )

    # --------------------------------------------------------
    # Compute pairwise cosine similarities
    # --------------------------------------------------------

    similarities = cosine_similarity(vectors)

    n = len(occurrences)

    # --------------------------------------------------------
    # Initialize clusters
    # --------------------------------------------------------

    parent = list(range(n))

    members = {
        i: {i}
        for i in range(n)
    }

    cluster_runs = {
        i: {occurrences[i]["run"]}
        for i in range(n)
    }

    def find(x):

        while parent[x] != x:

            parent[x] = parent[parent[x]]

            x = parent[x]

        return x

    # --------------------------------------------------------
    # Generate candidate pairs
    # --------------------------------------------------------

    edges = []

    for i in range(n):

        for j in range(i + 1, n):

            sim = similarities[i, j]

            if sim >= THRESHOLD:

                edges.append(
                    (sim, i, j)
                )

    # Highest similarity first
    edges.sort(
        key=lambda x: x[0],
        reverse=True
    )

    # --------------------------------------------------------
    # Merge clusters
    # --------------------------------------------------------

    for sim, i, j in edges:

        root_i = find(i)
        root_j = find(j)

        if root_i == root_j:
            continue

        # A cluster cannot contain multiple entities
        # originating from the same run.

        if not cluster_runs[root_i].isdisjoint(
            cluster_runs[root_j]
        ):
            continue

        # Complete-link constraint:
        # Every cross-cluster pair must meet the threshold.

        valid_merge = True

        for a in members[root_i]:

            for b in members[root_j]:

                if similarities[a, b] < THRESHOLD:

                    valid_merge = False
                    break

            if not valid_merge:
                break

        if not valid_merge:
            continue

        # Merge smaller cluster into larger cluster

        if len(members[root_i]) < len(members[root_j]):

            root_i, root_j = root_j, root_i

        parent[root_j] = root_i

        members[root_i].update(
            members.pop(root_j)
        )

        cluster_runs[root_i].update(
            cluster_runs.pop(root_j)
        )

    # --------------------------------------------------------
    # Extract final clusters
    # --------------------------------------------------------

    clusters = {}

    for i in range(n):

        root = find(i)

        clusters.setdefault(
            root,
            []
        ).append(i)

    # --------------------------------------------------------
    # Select representative entity from each cluster
    #
    # Representative = medoid:
    # The entity with the highest average similarity
    # to all other entities in its cluster.
    # --------------------------------------------------------

    results = []

    for cluster in clusters.values():

        if len(cluster) == 1:

            representative = cluster[0]

        else:

            cluster_sim = similarities[
                np.ix_(cluster, cluster)
            ]

            average_sim = cluster_sim.mean(
                axis=1
            )

            representative = cluster[
                int(np.argmax(average_sim))
            ]

        results.append({

            "entity": occurrences[
                representative
            ]["entity"],

            "run_count": len({
                occurrences[i]["run"]
                for i in cluster
            }),

        })

    return results

def dedupe_consensus(clusters):
    """Strongest-support first; drop any cluster whose representative is
    >= THRESHOLD similar to one already kept."""
    clusters = sorted(clusters, key=lambda c: (-c["run_count"], c["entity"]["name"]))
    kept, kept_vecs = [], []
    for c in clusters:
        v = get_embedding(c["entity"]["name"].strip()).reshape(1, -1)
        if kept_vecs and cosine_similarity(v, np.vstack(kept_vecs)).max() >= THRESHOLD:
            continue
        kept.append(c)
        kept_vecs.append(v)
    return kept

# ============================================================
# LOAD JSONL
# ============================================================

print("Loading input JSONL...")

records = []

with open(
    INPUT_FILE,
    "r",
    encoding="utf-8"
) as f:

    for line_number, line in enumerate(f, 1):

        if not line.strip():
            continue

        try:

            records.append(
                json.loads(line)
            )

        except json.JSONDecodeError as e:

            raise ValueError(
                f"Invalid JSON on line {line_number}: {e}"
            )


print(f"Loaded {len(records)} records.")


# ============================================================
# PROCESS RECORDS
# ============================================================

with open(
    OUTPUT_RUN1,
    "w",
    encoding="utf-8"
) as f_run1, open(
    OUTPUT_UNION,
    "w",
    encoding="utf-8"
) as f_union, open(
    OUTPUT_CONSENSUS,
    "w",
    encoding="utf-8"
) as f_consensus:

    for record_number, record in enumerate(
        records,
        start=1
    ):

        idx = record["idx"]

        runs = record.get(
            "runs",
            []
        )

        print(
            f"Processing {idx} "
            f"({record_number}/{len(records)})"
        )

        # ====================================================
        # FILE 1: RUN 1 ONLY
        # ====================================================

        run1_record = record.copy()

        run1_record["runs"] = [
            run
            for run in runs
            if run.get("run") == 1
        ]

        f_run1.write(
            json.dumps(run1_record, ensure_ascii=False)
            + "\n"
        )

        # ====================================================
        # FILE 2: UNION OF ALL RUNS
        # ====================================================

        union_clusters = cluster_entities(runs)

        union_entities = [
            cluster["entity"]
            for cluster in union_clusters
        ]

        union_record = record.copy()

        union_record["runs"] = [{

            "run": "union",

            "entities": union_entities

        }]

        f_union.write(
            json.dumps(union_record, ensure_ascii=False)
            + "\n"
        )

        # ====================================================
        # FILE 3: CONSENSUS OF AT LEAST 3/5 RUNS
        # ====================================================

        consensus_clusters = dedupe_consensus(
            [c for c in union_clusters if c["run_count"] >= CONSENSUS_RUNS]
        )
        consensus_entities = [c["entity"] for c in consensus_clusters]

        consensus_record = record.copy()

        consensus_record["runs"] = [{

            "run": "consensus",

            "entities": consensus_entities

        }]

        f_consensus.write(
            json.dumps(consensus_record, ensure_ascii=False)
            + "\n"
        )

        # ====================================================
        # PROGRESS
        # ====================================================

        print(
            f"  Run 1 entities: "
            f"{len(run1_record['runs'][0]['entities']) if run1_record['runs'] else 0}"
        )

        print(
            f"  Union entities: "
            f"{len(union_entities)}"
        )

        print(
            f"  Consensus entities: "
            f"{len(consensus_entities)}"
        )


# ============================================================
# CLOSE DATABASE
# ============================================================

db.close()


# ============================================================
# FINISHED
# ============================================================

print("\nProcessing complete!")

print(f"Run 1:      {OUTPUT_RUN1}")
print(f"Union:      {OUTPUT_UNION}")
print(f"Consensus:  {OUTPUT_CONSENSUS}")

print("\nNo new embeddings were generated.")
