#Environment loading
from dotenv import load_dotenv
import os

load_dotenv('.env', override=True)

NEO4J_URI = os.getenv('NEO4J_URI')
NEO4J_USERNAME = os.getenv('NEO4J_USERNAME')
NEO4J_PASSWORD = os.getenv('NEO4J_PASSWORD')
NEO4J_DATABASE = os.getenv('NEO4J_DATABASE') or 'neo4j'

#Neo4j connection
from langchain_neo4j import Neo4jGraph

kg = Neo4jGraph(
    url=NEO4J_URI,
    username=NEO4J_USERNAME,
    password=NEO4J_PASSWORD,
    database=NEO4J_DATABASE
)

#Global Config
VECTOR_INDEX_NAME = 'passages_10K_chunks'
VECTOR_NODE_LABEL = 'Chunk'
VECTOR_SOURCE_PROPERTY = 'text'
VECTOR_EMBEDDING_PROPERTY = 'textEmbedding'

# =========================
# BGE-M3 EMBEDDINGS (LOCAL)
# =========================
from langchain_core.embeddings import Embeddings
from FlagEmbedding import BGEM3FlagModel


class BGEEmbeddings(Embeddings):
    def __init__(self, model_name="BAAI/bge-m3"):
        self.model = BGEM3FlagModel(model_name, use_fp16=True)

    def embed_documents(self, texts):
        return self.model.encode(
            texts,
            batch_size=48,
            max_length=8192
        )["dense_vecs"]

    def embed_query(self, text):
        return self.model.encode(
            [text],
            batch_size=1,
            max_length=8192
        )["dense_vecs"][0]

embeddings = BGEEmbeddings("BAAI/bge-m3")

# =========================
# ENSURE UNIQUENESS CONSTRAINT
# =========================
kg.query("""
CREATE CONSTRAINT unique_chunk IF NOT EXISTS
FOR (c:Chunk) REQUIRE c.chunkId IS UNIQUE
""")

print("✅ Unique constraint ensured.")


# =========================
# CHECK NODE COUNT (OPTIONAL)
# =========================
result = kg.query("""
MATCH (n)
RETURN count(n) as nodeCount
""")

print(f"📊 Total nodes in DB: {result[0]['nodeCount']}")


# =========================
# CREATE VECTOR INDEX
# =========================
kg.query(f"""
CREATE VECTOR INDEX {VECTOR_INDEX_NAME} IF NOT EXISTS
FOR (c:{VECTOR_NODE_LABEL}) ON (c.{VECTOR_EMBEDDING_PROPERTY})
OPTIONS {{
  indexConfig: {{
    `vector.dimensions`: 1024,
    `vector.similarity_function`: 'cosine'
  }}
}}
""")

print("✅ Vector index created (or already exists).")

'''
# =========================
# COMPUTE EMBEDDINGS (BGE-M3) + STORE IN NEO4J
# =========================

batch_size = 48

# Get chunks without embeddings
result = kg.query("""
MATCH (c:Chunk)
WHERE c.textEmbedding IS NULL
RETURN c.chunkId AS id, c.text AS text
""")

print(f"🔍 Found {len(result)} chunks without embeddings")

for i in range(0, len(result), batch_size):
    batch = result[i:i + batch_size]

    texts = [r["text"] for r in batch]
    ids = [r["id"] for r in batch]

    vectors = embeddings.embed_documents(texts)

    rows = [
        {"id": id_, "embedding": vec}
        for id_, vec in zip(ids, vectors)
    ]

    kg.query("""
    UNWIND $rows AS row
    MATCH (c:Chunk {chunkId: row.id})
    CALL db.create.setNodeVectorProperty(c, 'textEmbedding', row.embedding)
    """, params={"rows": rows})

    print(f"✅ Processed {i + len(batch)} / {len(result)}")
'''