from dotenv import load_dotenv
from langchain_neo4j import Neo4jGraph
import os
import json
import glob

# =========================
# LOAD ENV VARIABLES
# =========================
load_dotenv('.env', override=True)

NEO4J_URI = os.getenv('NEO4J_URI')
NEO4J_USERNAME = os.getenv('NEO4J_USERNAME')
NEO4J_PASSWORD = os.getenv('NEO4J_PASSWORD')
NEO4J_DATABASE = os.getenv('NEO4J_DATABASE') or 'neo4j'
GEMINI_API_KEY = os.getenv('GEMINI_API_KEY')

# ==================  
# CREATE NEO4J GRAPH
# ==================

kg = Neo4jGraph(
    url=NEO4J_URI,
    username=NEO4J_USERNAME,
    password=NEO4J_PASSWORD,
    database=NEO4J_DATABASE
)

#Create Entity Nodes
merge_entity_query = """
UNWIND $nodes AS node

MERGE (e:Entity {id: node.id})

SET
    e.name = node.name,
    e.base_node = node.base_node,
    e.type = node.type

RETURN count(*)
"""

#Connect Entity to Source Chunk
chunk_entity_query = """
UNWIND $nodes AS node

MATCH (c:Chunk {chunkId: node.base_node})
MATCH (e:Entity {id: node.id})

MERGE (c)-[:MENTIONS]->(e)
"""

#Create Entity-to-Entity Relationships
edge_query = """
UNWIND $edges AS edge

MATCH (s:Entity {id: edge.source})
MATCH (t:Entity {id: edge.target})

MERGE (s)-[r:RELATED_TO]->(t)

SET
    r.type = edge.relation,
    r.base_node = edge.base_node

RETURN count(*)
"""

batch_size = 500

node_batch = []
edge_batch = []

files = sorted(
    glob.glob("checked_results2/*_checked2.json"),
    key=lambda x: int(os.path.basename(x).split("-")[0])
)

for file in files:
    with open(file, "r", encoding="utf-8") as f:
        data = json.load(f)

    node_batch.extend(data["Nodes"])
    edge_batch.extend(data["Edges"])

    if len(node_batch) >= batch_size:
        kg.query(merge_entity_query, {"nodes": node_batch})
        kg.query(chunk_entity_query, {"nodes": node_batch})
        node_batch = []

    if len(edge_batch) >= batch_size:
        kg.query(edge_query, {"edges": edge_batch})
        edge_batch = []

# Flush remaining records
if node_batch:
    kg.query(merge_entity_query, {"nodes": node_batch})
    kg.query(chunk_entity_query, {"nodes": node_batch})

if edge_batch:
    kg.query(edge_query, {"edges": edge_batch})