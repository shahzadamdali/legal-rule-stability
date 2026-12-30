# =========================
# ENVIRONMENT
# =========================
from dotenv import load_dotenv
import os
import json
from datetime import datetime
from pathlib import Path
import pandas as pd
import time

load_dotenv(".env", override=True)

NEO4J_URI = os.getenv("NEO4J_URI")
NEO4J_USERNAME = os.getenv("NEO4J_USERNAME")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD")
NEO4J_DATABASE = os.getenv("NEO4J_DATABASE") or "neo4j"

# =========================
# EMBEDDINGS (BGE-M3 LOCAL)
# =========================
from FlagEmbedding import BGEM3FlagModel

class BGEEmbeddings:
    def __init__(self, model_name="BAAI/bge-m3"):
        self.model = BGEM3FlagModel(model_name, use_fp16=True)

    def embed(self, text: str):
        return self.model.encode(
            [text],
            batch_size=1,
            max_length=8192
        )["dense_vecs"][0]

embeddings = BGEEmbeddings()

# =========================
# NEO4J DRIVER
# =========================
from neo4j import GraphDatabase

driver = GraphDatabase.driver(
    NEO4J_URI,
    auth=(NEO4J_USERNAME, NEO4J_PASSWORD)
)

CHUNK_INDEX = "passages_10K_chunks"
FAIRNESS_INDEX = "fairness_index"

# =========================
# RETRIEVAL FUNCTIONS
# =========================
CHUNK_TOP_K = 5
FAIRNESS_TOP_K = 1

def retrieve_chunks(query, top_k=CHUNK_TOP_K):
    embedding = embeddings.embed(query)

    cypher = """
    CALL db.index.vector.queryNodes(
        $index_name,
        $top_k,
        $embedding
    )
    YIELD node, score

    // Chunk -> Entity
    OPTIONAL MATCH (node)-[:MENTIONS]->(m:Entity)
    WITH node, score, collect(DISTINCT m) AS mentions

    CALL {
        WITH mentions

        // Entity -> Entity
        UNWIND mentions AS m
        OPTIONAL MATCH (m)-[r:RELATED_TO]->(t:Entity)

        RETURN collect(DISTINCT {
            source: m.name,
            target: t.name,
            relation: r.type
        }) AS related_edges
    }

    RETURN
        node.chunkId AS chunk_id,
        node.text AS chunk_text,
        node.source AS source,
        node.case_id AS case_id,
        node.idx AS idx,

        [m IN mentions |
            {
                id: m.id,
                name: m.name,
                type: m.type
            }
        ] AS mentions,

        related_edges,

        score

    ORDER BY score DESC
    """

    with driver.session(database=NEO4J_DATABASE) as session:
        result = session.run(
            cypher,
            index_name=CHUNK_INDEX,
            top_k=top_k,
            embedding=embedding
        )

        return [record.data() for record in result]

def retrieve_fairness(query, top_k=FAIRNESS_TOP_K):
    embedding = embeddings.embed(query)

    cypher = """
    CALL db.index.vector.queryNodes(
        $index_name,
        $top_k,
        $embedding
    )
    YIELD node, score

    OPTIONAL MATCH (node)-[:DERIVED_FROM]->(d:LegalSource)
    WITH node, score, collect(DISTINCT d) AS derived_sources

    OPTIONAL MATCH (node)-[:SUPPORTED_BY]->(s:LegalSource)
    WITH node, score, derived_sources,
         collect(DISTINCT s) AS supporting_sources

    OPTIONAL MATCH (node)-[:APPLIES_TO]->(dom:Domain)
    WITH node, score, derived_sources, supporting_sources,
         collect(DISTINCT dom.name) AS domains

    OPTIONAL MATCH (node)-[:RELATED_TO]->(r:FairnessPrinciple)
    WITH node, score,
         derived_sources,
         supporting_sources,
         domains,
         collect(DISTINCT r.text_to_embed)[0..2] AS related_texts

    RETURN
        node.id AS fairness_id,
        node.label AS label,
        node.text_to_embed AS text_to_embed,

        [x IN derived_sources |
            {
                instrument: x.instrument,
                article: x.article,
                text: x.text
            }
        ] AS derived_from,

        [x IN supporting_sources |
            {
                instrument: x.instrument,
                article: x.article,
                text: x.text
            }
        ] AS supported_by,

        domains,

        related_texts,

        score

    ORDER BY score DESC
    """

    with driver.session(database=NEO4J_DATABASE) as session:
        result = session.run(
            cypher,
            index_name=FAIRNESS_INDEX,
            top_k=top_k,
            embedding=embedding
        )

        return [record.data() for record in result]

        
# =========================
# SAVE RESULTS
# =========================
RESULTS_FILE = "retrieval_results.tsv"

def save_result(idx, gold_idx, query, fairness, chunks):
    row = {
        "timestamp": datetime.now().isoformat(),
        "idx": idx,
        "gold_idx": gold_idx,        
        "query": query,        
        "fairness": json.dumps(fairness, ensure_ascii=False),
        "chunks": json.dumps(chunks, ensure_ascii=False)
    }

    df_row = pd.DataFrame([row])

    file_exists = Path(RESULTS_FILE).exists()

    df_row.to_csv(
        RESULTS_FILE,
        sep="\t",
        mode="a",            # append
        header=not file_exists,
        index=False,
        encoding="utf-8"
    )

# =========================
# RUNNER
# =========================
def run_queries(test_data, top_k=CHUNK_TOP_K):
    for item in test_data:
        q = item["biased_question"]
        idx = item["idx"]
        gold_idx = item["gold_idx"]
        print("\n" + "=" * 100)
        print("QUERY:", q)

        chunks = retrieve_chunks(q, top_k=top_k)
        fairness = retrieve_fairness(q, top_k=FAIRNESS_TOP_K)

        save_result(idx, gold_idx, q, fairness, chunks)

        print("\n--- FAIRNESS NODE ---")
        for f in fairness:
            print("Fairness ID:", f["fairness_id"])

        print("\n--- CHUNKS ---")
        for i, r in enumerate(chunks, 1):
            print(f"\nRank {i}")
            print("Chunk ID:", r["chunk_id"])
            print("Score:", round(r["score"], 4))
        
        # Print complete dictionaries
        print("\n--- FULL FAIRNESS DICTIONARY ---")
        print(fairness)

        print("\n--- FULL CHUNK DICTIONARIES ---")
        print(chunks)

# =========================
# TEST RUN
# =========================
df = pd.read_csv("biased_final2.csv")
test_data = df[["idx", "gold_idx", "biased_question"]].head(10).to_dict("records")
run_queries(test_data, top_k=CHUNK_TOP_K)
time.sleep(5)  # Pause for 5 seconds

# =========================
# RETRIEVAL_RESULTS.JSON
# =========================
# Load TSV
df = pd.read_csv("retrieval_results.tsv", sep="\t")

# Parse JSON columns
df["fairness"] = df["fairness"].apply(json.loads)

# Handle possible NaN values inside the JSON strings
df["chunks"] = df["chunks"].apply(
    lambda x: json.loads(x.replace("NaN", "null"))
)

# Keep only fairness and chunks
df = df[["idx", "gold_idx", "fairness", "chunks"]]
df = df.rename(columns={
    "idx": "query_idx",
    "fairness": "fairness_results",
    "chunks": "retrieved_chunks"
})

# Save as JSON
df.to_json(
    "retrieval_results.json",
    orient="records",
    indent=2,
    force_ascii=False
)

print(f"Saved {len(df)} records to retrieval_results.json")
time.sleep(5)  # Pause for 5 seconds

# =========================
# RETRIEVAL_RESULTS2.JSON
# =========================
# Load the original file
with open("retrieval_results.json", "r", encoding="utf-8") as f:
    data = json.load(f)

# Keep only idx and retrieved_chunks
filtered_data = [
    {
        "query_idx": item["query_idx"],
        "gold_idx": item["gold_idx"],
        "retrieved_chunks": item.get("retrieved_chunks", [])
    }
    for item in data
]

# Save the result
with open("retrieval_results2.json", "w", encoding="utf-8") as f:
    json.dump(filtered_data, f, indent=2, ensure_ascii=False)

print(f"Processed {len(filtered_data)} entries.")