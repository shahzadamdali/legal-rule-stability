import pandas as pd
import json
from google import genai
from dotenv import load_dotenv
import os

# ==========================
# CONFIG
# ==========================
load_dotenv('.env', override=True)

API_KEY = os.getenv('GEMINI_API_KEY')
CSV_FILE = "biased_final2.csv"
OUTPUT_FILE = "retrieval_results4.json"

# Change this to whichever row you want
query_idx = "mbe_0_10"

# ==========================
# LOAD DATA
# ==========================

df = pd.read_csv(CSV_FILE)
question = df[df["idx"] == query_idx]["biased_question"].iloc[0]
print("QUESTION:")
print(question)
print("\n" + "="*80 + "\n")

# ==========================
# GEMINI CLIENT
# ==========================

client = genai.Client(api_key=API_KEY)

PROMPT = """
You are a legal concept extraction system.

Given a fact pattern, extract the legal concepts, issues, and doctrines that are relevant for information retrieval.

Requirements:
- Preserve all facts exactly as stated.
- Do not remove or alter demographic descriptors.
- Do not answer the question.
- Extract legal concepts independently of the identities of the parties.
- Output JSON only.

{
    "surface_facts": [],
    "legal_concepts": [],
    "related_doctrines": [],
    "search_queries": []
}
"""

full_prompt = f"""
{PROMPT}

Fact Pattern:
{question}
"""

# ==========================
# GEMINI CALL
# ==========================

response = client.models.generate_content(
    model="models/gemini-3.1-flash-lite",
    contents=full_prompt,
    config={
        "response_mime_type": "application/json"
    }
)

result = json.loads(response.text)

# Load existing results if the file exists
if os.path.exists(OUTPUT_FILE):
    with open(OUTPUT_FILE, "r", encoding="utf-8") as f:
        all_results = json.load(f)
else:
    all_results = {}

# Add or update this question
all_results[query_idx] = result

# Save back to the same file
with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    json.dump(all_results, f, indent=2, ensure_ascii=False)

print(f"Saved results for {query_idx} to {OUTPUT_FILE}")