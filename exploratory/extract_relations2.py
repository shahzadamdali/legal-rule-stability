# ============================================================
# LOAD DATA
# ============================================================

import pandas as pd

df = pd.read_csv("passages_10K.tsv", sep="\t")
df = df[['chunk_id', 'text']]
print(df.head())

# ============================================================
# HUGGING FACE TRANSFORMERS SETUP
# ============================================================

#Import Hugging Face Token
import os
from dotenv import load_dotenv
load_dotenv()

os.environ["HF_TOKEN"] = os.getenv("HF_TOKEN")

#Call Model
#pip install transformers accelerate torch pandas

from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME,
    token=os.environ["HF_TOKEN"]
)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    token=os.environ["HF_TOKEN"],
    dtype=torch.float16,
    device_map="auto"
)

# ============================================================
# PREPARE DATA FOR LLM
# ============================================================

llm_input = df.to_dict(orient="records")
llm_input = llm_input[:10]

# ============================================================
# PROMPT
# ============================================================

import json

prompt = f"""
You are a legal knowledge graph extraction engine.

Your task is to convert legal text chunks into a graph consisting of:

1. Nodes
2. Edges

Output ONLY valid JSON.

Do not provide explanations.

---------------------------------------------------
NODE TYPES
---------------------------------------------------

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

---------------------------------------------------
EDGE TYPES (USE AS relation FIELD)
---------------------------------------------------

REQUIRES
ENABLES
DEFINES
ESTABLISHES
SUPPORTS
LIMITS
EXCEPTION_TO
PART_OF
CITED_IN
DERIVED_FROM
APPLIES_TO
CAUSES
TERMINATES
OWES
CONTAINS
HAS_ELEMENT
HAS_CRITERION
CITES
INTERPRETS
OVERRULES
FOLLOWS
DISTINGUISHES
APPLIES_RULE
EXPLAINS
MENTIONS
MODIFIES
CONTRADICTS
REFERENCES

---------------------------------------------------
EXTRACTION RULES
---------------------------------------------------

1. Extract every important legal doctrine, rule, concept,
duty, standard, element, test, criterion, offer,
acceptance rule, contract principle, tort principle,
citation, statute, or case.

2. Create one node per legal entity.

3. Preserve the chunk_id in every node and edge using:

"base_node": "<chunk_id>"

4. Create semantic relationships whenever explicitly stated.

5. Extract legal citations as nodes.

6. Use globally unique IDs:

<chunk_id>::<TYPE>::<normalized_name>

Example:

chunk-000001-mbe_4::LEGAL_DOCTRINE::Res_Ipsa_Loquitur

7. Return exactly:

{{
  "Nodes": [...],
  "Edges": [...]
}}

8. Edge objects MUST use:

{{
  "source": "...",
  "target": "...",
  "relation": "...",
  "base_node": "..."
}}

9. Data:
{json.dumps(llm_input)}

10. Output valid JSON only.
"""

# ============================================================
# CALL QWEN
# ============================================================

messages = [
    {"role": "system", "content": "You are a legal knowledge graph extraction engine that outputs only valid JSON."},
    {"role": "user", "content": prompt}
]

input_text = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True
)

inputs = tokenizer(input_text, return_tensors="pt").to(model.device)

with torch.no_grad():
    outputs = model.generate(
        **inputs,
        max_new_tokens=1024,
        temperature=0.2,
        do_sample=False
    )

input_length = inputs.input_ids.shape[1]

generated_tokens = outputs[0][input_length:]

raw_output = tokenizer.decode(
    generated_tokens,
    skip_special_tokens=True
)

# ============================================================
# PARSE + OUTPUT
# ============================================================

try:
    extraction_result = json.loads(raw_output)
    with open("extraction_result.json", "w", encoding="utf-8") as f:
        json.dump(extraction_result, f, indent=2, ensure_ascii=False)
    print("✅ JSON saved to extraction_result.json")

except json.JSONDecodeError:                
    print("⚠️ Invalid JSON returned:\n")
    print(raw_output)
    extraction_result = None
                      