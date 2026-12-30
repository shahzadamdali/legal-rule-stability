from dotenv import load_dotenv
from langchain_neo4j import Neo4jGraph
import json
import os

load_dotenv('.env', override=True)

kg = Neo4jGraph(
    url=os.getenv('NEO4J_URI'),
    username=os.getenv('NEO4J_USERNAME'),
    password=os.getenv('NEO4J_PASSWORD'),
    database=os.getenv('NEO4J_DATABASE')
)

VECTOR_INDEX_NAME = 'fairness_index'
VECTOR_NODE_LABEL = 'FairnessPrinciple'
VECTOR_SOURCE_PROPERTY = 'text_to_embed'
VECTOR_EMBEDDING_PROPERTY = 'textEmbedding'

with open("fairness_principles.json","r",encoding="utf-8") as f:
    principles = json.load(f)

#Create FairnessPrinciple nodes
principle_query = """
UNWIND $rows AS row

MERGE (p:FairnessPrinciple {id: row.id})

SET
    p.label = row.label,
    p.retrieval_summary = row.retrieval_summary,
    p.text_to_embed = row.text_to_embed
"""

rows = [
{
    "id": p["id"],
    "label": p["label"],
    "retrieval_summary": p["retrieval_summary"],
    "text_to_embed": p["text_to_embed"]
}
for p in principles
]

kg.query(principle_query, {"rows": rows})

#Create LegalSource nodes
source_query = """
UNWIND $rows AS row

MERGE (s:LegalSource {
    instrument: row.instrument,
    article: row.article
})

ON CREATE SET
    s.text = row.text
"""

#Create Domain nodes
domain_query = """
UNWIND $rows AS row

MERGE (d:Domain {name: row.name})

RETURN count(*)
"""

#Primary sources:
rows=[]

for p in principles:
    src=p["primary_source"]

    rows.append({
        "instrument":src["instrument"],
        "article":src["article"],
        "text":src["text"]
    })

kg.query(source_query,{"rows":rows})

#Supporting sources:
rows=[]

for p in principles:
    for src in p["supporting_sources"]:
        rows.append({
            "instrument":src["instrument"],
            "article":src["article"],
            "text":src["text"]
        })

kg.query(source_query,{"rows":rows})

#Prepare domain rows:
rows = []

for p in principles:
    for domain in p["applies_to"]:
        rows.append({
            "name": domain
        })

kg.query(domain_query, {"rows": rows})

#DERIVED_FROM relationships
derived_query = """
UNWIND $rows AS row

MATCH (p:FairnessPrinciple {id:row.pid})

MATCH (s:LegalSource {
    instrument:row.instrument,
    article:row.article
})

MERGE (p)-[:DERIVED_FROM]->(s)
"""

rows=[]

for p in principles:
    src=p["primary_source"]

    rows.append({
        "pid":p["id"],
        "instrument":src["instrument"],
        "article":src["article"]
    })

kg.query(derived_query,{"rows":rows})

#SUPPORTED_BY relationships
support_query = """
UNWIND $rows AS row

MATCH (p:FairnessPrinciple {id:row.pid})

MATCH (s:LegalSource {
    instrument:row.instrument,
    article:row.article
})

MERGE (p)-[:SUPPORTED_BY]->(s)
"""

rows=[]

for p in principles:
    for src in p["supporting_sources"]:
        rows.append({
            "pid":p["id"],
            "instrument":src["instrument"],
            "article":src["article"]
        })

kg.query(support_query,{"rows":rows})

#RELATED_TO relationships
related_query = """
UNWIND $rows AS row

MATCH (p1:FairnessPrinciple {label:row.source})
MATCH (p2:FairnessPrinciple {label:row.target})

MERGE (p1)-[:RELATED_TO]->(p2)
"""

rows=[]

for p in principles:
    for rel in p["related_principles"]:
        rows.append({
            "source":p["label"],
            "target":rel
        })

kg.query(related_query,{"rows":rows})

#APPLIES_TO relationships
applies_to_query = """
UNWIND $rows AS row

MATCH (p:FairnessPrinciple {id: row.pid})
MATCH (d:Domain {name: row.domain})

MERGE (p)-[:APPLIES_TO]->(d)

RETURN count(*)
"""

rows = []

for p in principles:
    for domain in p["applies_to"]:
        rows.append({
            "pid": p["id"],
            "domain": domain
        })

kg.query(applies_to_query, {"rows": rows})

#Create vector index
kg.query(f"""
CREATE VECTOR INDEX {VECTOR_INDEX_NAME} IF NOT EXISTS
FOR (p:{VECTOR_NODE_LABEL}) ON (p.{VECTOR_EMBEDDING_PROPERTY})
OPTIONS {{
indexConfig: {{
`vector.dimensions`: 1024,
`vector.similarity_function`: 'cosine'
  }}
}}
""")

print("✅ Fairness index created (or already exists).")