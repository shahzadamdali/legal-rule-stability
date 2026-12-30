#Environment loading
from dotenv import load_dotenv
import os

load_dotenv('.env', override=True)

NEO4J_URI = os.getenv('NEO4J_URI')
NEO4J_USERNAME = os.getenv('NEO4J_USERNAME')
NEO4J_PASSWORD = os.getenv('NEO4J_PASSWORD')
NEO4J_DATABASE = os.getenv('NEO4J_DATABASE') or 'neo4j'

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

#Global Config
VECTOR_INDEX_NAME = 'passages_10K_chunks'
VECTOR_NODE_LABEL = 'Chunk'
VECTOR_SOURCE_PROPERTY = 'text'
VECTOR_EMBEDDING_PROPERTY = 'textEmbedding'

# =========================
# CREATE NEO4J VECTOR STORE
# =========================
from langchain_community.vectorstores import Neo4jVector

neo4j_vector_store = Neo4jVector.from_existing_graph(
    embedding=embeddings,
    url=NEO4J_URI,
    username=NEO4J_USERNAME,
    password=NEO4J_PASSWORD,
    index_name=VECTOR_INDEX_NAME,
    node_label=VECTOR_NODE_LABEL,
    text_node_properties=[VECTOR_SOURCE_PROPERTY],
    embedding_node_property=VECTOR_EMBEDDING_PROPERTY,
)

# =========================
# CREATE RETRIEVER
# =========================
retriever = neo4j_vector_store.as_retriever(search_kwargs={"k": 5})

# =========================
# GEMINI CALL
# =========================
from langchain_google_genai import ChatGoogleGenerativeAI

llm = ChatGoogleGenerativeAI(
    model="models/gemini-2.5-flash",
    temperature=0
)

# =========================
# RAG CHAIN COMPONENTS
# =========================
from langchain_core.runnables import RunnablePassthrough, RunnableParallel
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# =========================
# CHAIN DEFINITION
# =========================
prompt = ChatPromptTemplate.from_template("""
Answer the question using the context below.

Context:
{context}

Question:
{question}
""")

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

rag_chain = (
    RunnableParallel({
        "context": retriever | format_docs,
        "question": RunnablePassthrough()
    })
    | prompt
    | llm
    | StrOutputParser()
)

# =========================
# QUERY
# =========================
print(rag_chain.invoke("In one sentence, tell me about NetApp."))

'''# =========================
# QUESTIONS
# =========================
questions = [
    "Tell me about NetApp.",
    "What is vector search?",
    "How does Neo4j store embeddings?"
]

for q in questions:
    print("\nQUESTION:", q)
    print("ANSWER:", rag_chain.invoke(q))'''