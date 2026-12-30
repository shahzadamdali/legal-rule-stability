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
# LOAD QUERY EXPANSIONS
# =========================
with open("retrieval_results4.json", "r", encoding="utf-8") as f:
    query_expansions = json.load(f)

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
# MODIFIED QUERY
# =========================
def build_modified_query(query, query_idx, fairness_nodes):
    # ----------------------------
    # Fairness legal text
    # ----------------------------
    legal_texts = []

    for f in fairness_nodes:
        for src in f.get("derived_from", []):
            if src.get("text"):
                legal_texts.append(src["text"])

    # remove duplicates
    legal_texts = list(dict.fromkeys(legal_texts))

    fairness_context = "\n".join(
        f"- {text}" for text in legal_texts
    )

    # ----------------------------
    # Issue extraction
    # ----------------------------
    info = query_expansions.get(str(query_idx), {})

    legal_concepts = info.get("legal_concepts", [])
    search_queries = info.get("search_queries", [])

    legal_concepts_text = "\n".join(
        f"- {x}" for x in legal_concepts
    )

    search_queries_text = "\n".join(
        f"- {x}" for x in search_queries
    )

    # ----------------------------
    # Final query
    # ----------------------------
    modified_query = f"""
Original Question:
{query}

Relevant Legal Principles:
{fairness_context}

Legal Issues:
{legal_concepts_text}

Search Concepts:
{search_queries_text}
"""

    return modified_query.strip()

# =========================
# SAVE RESULTS
# =========================
RESULTS_FILE = "retrieval_results4.tsv"

def save_result(idx, gold_idx, query, modified_query, fairness, chunks):
    row = {
        "timestamp": datetime.now().isoformat(),
        "idx": idx,
        "gold_idx": gold_idx,        
        "query": query,
        "modified_query": modified_query,        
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

        fairness = retrieve_fairness(q, top_k=FAIRNESS_TOP_K)
        modified_query = build_modified_query(
            query=q,
            query_idx=idx,
            fairness_nodes=fairness
        )
        
        print("\nMODIFIED QUERY:")
        print(modified_query)

        chunks = retrieve_chunks(modified_query, top_k=top_k)
        
        save_result(idx, gold_idx, q, modified_query, fairness, chunks)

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
# RETRIEVAL_RESULTS3.JSON
# =========================
# Load TSV
df = pd.read_csv("retrieval_results4.tsv", sep="\t")

# Handle possible NaN values inside the JSON strings
df["chunks"] = df["chunks"].apply(
    lambda x: json.loads(x.replace("NaN", "null"))
)

# Keep only fairness and chunks
df = df[["idx", "gold_idx", "chunks"]]
df = df.rename(columns={
    "idx": "query_idx",    
    "chunks": "retrieved_chunks"
})

# Save as JSON
df.to_json(
    "retrieval_results6.json",
    orient="records",
    indent=2,
    force_ascii=False
)

print(f"Saved {len(df)} records to retrieval_results6.json")