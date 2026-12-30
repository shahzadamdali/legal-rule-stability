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
OUTPUT_FILE = "retrieval_results7.json"

# Change this to whichever row you want
query_idx = "mbe_0_1"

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
You are a legal entity extraction system.

Given a legal fact pattern, extract only the legal entities that are useful for retrieval.

For each extracted entity, output:
- "name": the canonical legal name.
- "type": one of the following:

LEGAL_DOCTRINE
LEGAL_RULE
LEGAL_CONCEPT
LEGAL_CRITERION
LEGAL_STANDARD
LEGAL_DUTY
LEGAL_RIGHT
LEGAL_EXCEPTION
LEGAL_DEFENSE
LEGAL_PROCEDURE
LEGAL_EVENT
LEGAL_PARTY
LEGAL_ACTOR
LEGAL_CITATION
LEGAL_CASE
LEGAL_STATUTE
LEGAL_TEST
LEGAL_ELEMENT
LEGAL_REMEDY
LEGAL_OFFER
LEGAL_CONTRACT_TERM
LEGAL_JURISDICTION
LEGAL_COURT
LEGAL_REGULATION

Requirements:
- Preserve legal terminology exactly.
- Do not answer the legal question.
- Do not invent entities that are not reasonably implied.
- Use the canonical legal term or case name whenever possible. For example, output "Real-property owner" rather than "owner" or "property owner"
- Output JSON only.

{
  "entities": [
    {
      "type": "LEGAL_CONCEPT",
      "name": "..."
    }
  ]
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