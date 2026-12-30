from dotenv import load_dotenv
import os

# Common data processing
import json
import textwrap

# LangChain (core + community)
from langchain_neo4j import Neo4jGraph
from langchain_community.vectorstores import Neo4jVector
from langchain_text_splitters import RecursiveCharacterTextSplitter

#from langchain.chains import create_retrieval_chain
from langchain_core.runnables import RunnablePassthrough, RunnableParallel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

# Gemini LLM
from langchain_google_genai import ChatGoogleGenerativeAI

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


# =========================
# LOAD ENV VARIABLES
# =========================
load_dotenv('.env', override=True)

NEO4J_URI = os.getenv('NEO4J_URI')
NEO4J_USERNAME = os.getenv('NEO4J_USERNAME')
NEO4J_PASSWORD = os.getenv('NEO4J_PASSWORD')
NEO4J_DATABASE = os.getenv('NEO4J_DATABASE') or 'neo4j'
GEMINI_API_KEY = os.getenv('GEMINI_API_KEY')


# =========================
# GLOBAL CONFIG
# =========================
VECTOR_INDEX_NAME = 'passages_10K_chunks'
VECTOR_NODE_LABEL = 'Chunk'
VECTOR_SOURCE_PROPERTY = 'text'
VECTOR_EMBEDDING_PROPERTY = 'textEmbedding'


# =========================
# INIT EMBEDDINGS (BGE-M3)
# =========================
embeddings = BGEEmbeddings("BAAI/bge-m3")

#replace OpenAIEmbeddings() with embeddings everywhere in code

# ==================  
# CREATE NEO4J GRAPH
# ==================

#Neo4j connection
from langchain_neo4j import Neo4jGraph
import pandas as pd

kg = Neo4jGraph(
    url=NEO4J_URI,
    username=NEO4J_USERNAME,
    password=NEO4J_PASSWORD,
    database=NEO4J_DATABASE
)


#Cypher query
batch_size = 500

merge_chunk_node_query = """
UNWIND $rows AS row
MERGE (c:Chunk {chunkId: row.chunkId})
SET
    c.text = row.text,
    c.source = row.source,
    c.case_id = row.case_id,
    c.idx = row.idx
RETURN count(c)
"""

#Load TSV
df = pd.read_csv("passages_10K.tsv", sep="\t")

#Insert nodes into Neo4j
for i in range(0, len(df), batch_size):

    batch_df = df.iloc[i:i+batch_size]

    rows = [
        {
            "chunkId": r["chunk_id"],
            "text": r["text"],
            "source": r["source"],
            "case_id": r["case_id"],
            "idx": r["idx"]
        }
        for _, r in batch_df.iterrows()
    ]

    kg.query(merge_chunk_node_query, params={"rows": rows})

    print(f"Inserted {min(i + batch_size, len(df))} chunks...")
    
