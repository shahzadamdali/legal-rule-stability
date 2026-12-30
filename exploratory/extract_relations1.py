# ===========================================================
# INSTALL DEPENDENCIES
# ===========================================================

#pip install -q google-genai pandas tqdm tenacity pytz
#tenacity is a Python library that makes it easy to retry operations that fail temporarily.
#pytz is a Python library that allows accurate and cross-platform timezone calculations using the IANA time zone database.

# ============================================================
# IMPORTS
# ============================================================

import os
import json
import pandas as pd
import asyncio
import time
import logging
import pytz

from tqdm import tqdm
from tenacity import retry, stop_after_attempt, wait_exponential, before_sleep
from functools import partial
from collections import deque
from datetime import datetime, timedelta
from dotenv import load_dotenv

from google import genai

# ============================================================
# GLOBAL VARIABLES
# ============================================================

global shutdown_requested

# ============================================================
# CONFIGURATION
# ============================================================

load_dotenv('.env', override=True)

GEMINI_API_KEY = os.getenv('GEMINI_API_KEY')
client = genai.Client(api_key=GEMINI_API_KEY)
MODEL_NAME = "models/gemini-2.5-flash"

BATCH_SIZE = 25

request_times = deque()
rpm_lock = asyncio.Lock()
RPM_LIMIT = 4

TPM_LIMIT = 175_000
RPD_LIMIT = 200

token_window = deque()      # (timestamp, token_count)
token_lock = asyncio.Lock()

requests_today = 0
request_lock = asyncio.Lock()

shutdown_requested = False

total_requests = 0
valid_json_count = 0
schema_compliant_count = 0

# ============================================================
# OUTPUT METRICS
# ============================================================

batch_metrics = []

pipeline_start_time = None

INPUT_TOKEN_COST = 0.30 / 1_000_000
OUTPUT_TOKEN_COST = 2.50 / 1_000_000

# ============================================================
# ALLOWED NODE TYPES
# ============================================================

NODE_TYPES = [
    "LEGAL_DOCTRINE",
    "LEGAL_RULE",
    "LEGAL_CONCEPT",
    "LEGAL_CRITERION",
    "LEGAL_STANDARD",
    "LEGAL_DUTY",
    "LEGAL_RIGHT",
    "LEGAL_EXCEPTION",
    "LEGAL_DEFENSE",
    "LEGAL_PROCEDURE",
    "LEGAL_EVENT",
    "LEGAL_PARTY",
    "LEGAL_ACTOR",
    "LEGAL_CITATION",
    "LEGAL_CASE",
    "LEGAL_STATUTE",
    "LEGAL_TEST",
    "LEGAL_ELEMENT",
    "LEGAL_REMEDY",
    "LEGAL_OFFER",
    "LEGAL_CONTRACT_TERM",
    "LEGAL_JURISDICTION",
    "LEGAL_COURT",
    "LEGAL_REGULATION"
]

# ============================================================
# ALLOWED EDGE RELATIONS
# ============================================================

EDGE_RELATIONS = [
    "REQUIRES",
    "ENABLES",
    "DEFINES",
    "ESTABLISHES",
    "SUPPORTS",
    "LIMITS",
    "EXCEPTION_TO",
    "PART_OF",
    "CITED_IN",
    "DERIVED_FROM",
    "APPLIES_TO",
    "CAUSES",
    "TERMINATES",
    "OWES",
    "CONTAINS",
    "HAS_ELEMENT",
    "HAS_CRITERION",
    "CITES",
    "INTERPRETS",
    "OVERRULES",
    "FOLLOWS",
    "DISTINGUISHES",
    "APPLIES_RULE",
    "EXPLAINS",
    "MENTIONS",
    "MODIFIES",
    "CONTRADICTS",
    "REFERENCES"
]

# ============================================================
# RESPONSE SCHEMA
# ============================================================

response_schema = {
    "type": "object",
    "properties": {
        "Nodes": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "type": {
                        "type": "string",
                        "enum": NODE_TYPES
                    },
                    "name": {"type": "string"},
                    "base_node": {"type": "string"}
                },
                "required": [
                    "id",
                    "type",
                    "name",
                    "base_node"
                ]
            }
        },
        "Edges": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "source": {"type": "string"},
                    "target": {"type": "string"},
                    "relation": {
                        "type": "string",
                        "enum": EDGE_RELATIONS
                    },
                    "base_node": {"type": "string"}
                },
                "required": [
                    "source",
                    "target",
                    "relation",
                    "base_node"
                ]
            }
        }
    },
    "required": ["Nodes", "Edges"]
}

# ============================================================
# SYSTEM PROMPT
# ============================================================

SYSTEM_PROMPT = """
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

{
  "Nodes": [...],
  "Edges": [...]
}

8. Edge objects MUST use:

{
  "source": "...",
  "target": "...",
  "relation": "...",
  "base_node": "..."
}

9. Output valid JSON only.
"""

# ============================================================
# RETRY LOGIC
# ============================================================
# at_retry is a decorator that adds retry behavior to a function without modifying the function's actual implementation.

#To get exact error type
logger = logging.getLogger(__name__)

def log_retry(retry_state):
    exc = retry_state.outcome.exception()

    logger.warning(
        f"Retrying due to: {type(exc).__name__} -> {exc}"
    )

@retry(
    stop=stop_after_attempt(3), #if 3 attempts fail, the exception is raised to the caller
    wait=wait_exponential(multiplier=2, min=2, max=60), #base = 2, min wait = 2s, max wait = 60s, exponential backoff
    before_sleep=log_retry   
)

async def generate_graph(prompt):

    async with rpm_lock:

        now = time.time()

        while request_times and now - request_times[0] > 60:
            request_times.popleft()

        if len(request_times) >= RPM_LIMIT:

            sleep_time = 60 - (now - request_times[0])

            if sleep_time > 0:
                await asyncio.sleep(sleep_time)

            now = time.time()

            while request_times and now - request_times[0] > 60:
                request_times.popleft()

        request_times.append(time.time())

    response = await client.aio.models.generate_content(
        model=MODEL_NAME,
        contents=prompt,
        config={
            "temperature": 0,
            "response_mime_type": "application/json",
            "response_schema": response_schema
        }
    )

    return response

# ============================================================
# JSON CLEANER
# ============================================================

def clean_json_response(text):
    """
    Safety cleaner in case model wraps JSON.
    Usually unnecessary when using response_schema,
    but retained as a safeguard.
    """

    text = text.strip()

    if text.startswith("```json"):
        text = text.replace("```json", "", 1)

    if text.startswith("```"):
        text = text.replace("```", "", 1)

    if text.endswith("```"):
        text = text[:-3]

    return text.strip()

# ============================================================
# SCHEMA COMPLIANCE CHECKER
# ============================================================

def is_schema_compliant(result):

    if not isinstance(result, dict):
        return False

    nodes = result.get("Nodes")
    edges = result.get("Edges")

    if not isinstance(nodes, list) or not isinstance(edges, list):
        return False

    # NODE CHECKS
    for node in nodes:

        # Required fields present
        for field in ["id", "type", "name", "base_node"]:
            if field not in node:
                return False

        # ID is a non-empty string
        if not isinstance(node["id"], str) or not node["id"].strip():
            return False

        # Name is a non-empty string
        if not isinstance(node["name"], str) or not node["name"].strip():
            return False

        # base_node is a non-empty string
        if not isinstance(node["base_node"], str) or not node["base_node"].strip():
            return False

        # Type is a valid enum
        if node["type"] not in NODE_TYPES:
            return False

    # EDGE CHECKS
    for edge in edges:

        # Required fields present
        for field in ["source", "target", "relation", "base_node"]:
            if field not in edge:
                return False

        # Source and target are non-empty strings
        if not isinstance(edge["source"], str) or not edge["source"].strip():
            return False

        if not isinstance(edge["target"], str) or not edge["target"].strip():
            return False

        # base_node is a non-empty string
        if not isinstance(edge["base_node"], str) or not edge["base_node"].strip():
            return False

        # Relation is a valid enum
        if edge["relation"] not in EDGE_RELATIONS:
            return False

    return True

# ============================================================
# LOAD DATA
# ============================================================

df = pd.read_csv("passages_10K.tsv", sep="\t")
required_columns = {"chunk_id", "text"}

if not required_columns.issubset(df.columns):
    raise ValueError(
        f"DataFrame must contain columns: {required_columns}"
    )

# ============================================================
# WORKER FUNCTION
# ============================================================

async def process_batch(start):
    global shutdown_requested
    global total_requests
    global valid_json_count
    global schema_compliant_count
    global requests_today
    global failed_batches

    if shutdown_requested:
        return {
            "nodes": [],
            "edges": [],
            "failed": None,
            "rate_limited": False
        }

    batch = df.iloc[start:start + BATCH_SIZE]

    records = batch[
        ["chunk_id", "text"]
    ].to_dict(orient="records")

    prompt = (
        SYSTEM_PROMPT
        + "\n\nINPUT:\n"
        + json.dumps(records, ensure_ascii=False)
    )

    prompt_chars = len(prompt)
    estimated_tokens = prompt_chars / 4

    print(
        f"\nBatch {start}"
        f" | Characters: {prompt_chars:,}"
        f" | Estimated Tokens: {estimated_tokens:,.0f}"
    )
  
    try:
        # ---------------------------
        # TPM CHECK
        # ---------------------------

        while True:

            async with token_lock:

                now = time.time()

                while (
                    token_window
                    and now - token_window[0][0] > 60
                ):
                    token_window.popleft()

                tokens_used = sum(
                    tokens
                    for _, tokens in token_window
                )

                if (
                    tokens_used + estimated_tokens
                    <= TPM_LIMIT
                ):

                    token_window.append(
                        (
                            time.time(),
                            estimated_tokens
                        )
                    )

                    break

                sleep_time = max(
                    1,
                    60 - (
                        now - token_window[0][0]
                    )
                )

                print(
                    f"TPM limit reached. "
                    f"Sleeping {sleep_time:.1f}s"
                )

            await asyncio.sleep(sleep_time)

        # ---------------------------
        # RPD CHECK
        # ---------------------------

        async with request_lock:
                        
            if requests_today >= RPD_LIMIT:
                shutdown_requested = True
                print(f"\nDaily request limit reached ({RPD_LIMIT}). Shutting down gracefully...")
                
                

                pacific = pytz.timezone("America/Los_Angeles")
                pkt = pytz.timezone("Asia/Karachi")

                now_pacific = datetime.now(pacific)
                midnight_pacific = (now_pacific + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
                resume_time = midnight_pacific.astimezone(pkt)

                print(f"Come back tomorrow at {resume_time.strftime('%I:%M %p %Z')} to resume.")
                
                return {
                    "nodes": [],
                    "edges": [],
                    "failed": None,
                    "rate_limited": False
                }

        # API call
        try:
            response = await generate_graph(prompt)

        except Exception as e:
            shutdown_requested = True
            print(f"\nBatch starting at row {start} failed:")
            print(e)

            return {
                "nodes": [],
                "edges": [],
                "failed": start,
                "rate_limited": False
            }
        
        #Get token usage from response metadata
        usage = getattr(response, "usage_metadata", None)
        input_tokens = getattr(usage, "prompt_token_count", 0) if usage else 0
        output_tokens = getattr(usage, "candidates_token_count", 0) if usage else 0
        total_tokens = getattr(usage, "total_token_count", 0) if usage else (input_tokens + output_tokens)

        #Calculate cost
        batch_cost = (
            (input_tokens * INPUT_TOKEN_COST) +
            (output_tokens * OUTPUT_TOKEN_COST)
        )

        # Increment successful request count
        async with request_lock:
            requests_today += 1
            total_requests += 1
        
        try:
            result = response.parsed
            valid_json_count += 1  #parsed successfully = valid JSON

            # Schema compliance check
            if is_schema_compliant(result):
                schema_compliant_count += 1

        except Exception:

            text = response.text
            text = clean_json_response(text)
            result = json.loads(text)
            valid_json_count += 1  #still valid JSON, just needed cleaning

        if not isinstance(result, dict):
            raise ValueError("Result is not a dictionary")

        nodes = result.get("Nodes") or []
        edges = result.get("Edges") or []

        num_chunks = len(batch)
        avg_nodes_per_chunk = len(nodes) / num_chunks
        avg_edges_per_chunk = len(edges) / num_chunks

        batch_metrics.append({
            "batch_start": start,
            "chunks": num_chunks,
            "nodes": len(nodes),
            "edges": len(edges),

            "avg_nodes_per_chunk": avg_nodes_per_chunk,
            "avg_edges_per_chunk": avg_edges_per_chunk,

            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": total_tokens,
            "avg_output_tokens_per_chunk": output_tokens / num_chunks,

            "batch_cost": batch_cost,

            "rate_limited": result["rate_limited"]
        })

        if not isinstance(nodes, list) or not isinstance(edges, list):
            raise ValueError("Nodes or edges are not lists")

        batch_index = (start // BATCH_SIZE) + 1

        with open(f"batch_{batch_index:03d}.json", "w", encoding="utf-8") as f:
            json.dump(
                {
                    "nodes": nodes,
                    "edges": edges
                },
                f,
                ensure_ascii=False,
                indent=2
            )
        
        #Save checkpoint
        with open("checkpoint.json", "w") as f:
            json.dump({
                "last_completed_batch": batch_index,
                "failed_batches": failed_batches
            }, f)
        
        #Update running metrics
        with open("metrics_running.json", "w") as f:
            json.dump({
                "total_requests": total_requests,
                "valid_json_count": valid_json_count,
                "schema_compliant_count": schema_compliant_count,
                "requests_today": requests_today
            }, f)

        return {
            "nodes": nodes,
            "edges": edges,
            "failed": None,
            "rate_limited": False
        }

    except Exception as e:

        print(
            f"\nBatch starting at row {start} failed:"
        )

        print(e)

        return {
            "nodes": [],
            "edges": [],
            "failed": start
        }

# ============================================================
# EXTRACTION LOOP
# ============================================================

async def main():
    global pipeline_start_time
    global pipeline_start_time
    global total_requests
    global valid_json_count
    global schema_compliant_count
    global requests_today
    global batch_metrics
    global failed_batches
    failed_batches = []
    

    # Load accumulated metrics from previous days
    if os.path.exists("batch_metrics.json"):
        with open("batch_metrics.json") as f:
            batch_metrics = json.load(f)
        batch_metrics = [m for m in batch_metrics if m.get("type") != "pipeline_summary"]
        print(f"Loaded {len(batch_metrics)} existing batch metrics")

    # Load running validity counters
    if os.path.exists("metrics_running.json"):
        with open("metrics_running.json") as f:
            data = json.load(f)
            total_requests = data.get("total_requests", 0)
            valid_json_count = data.get("valid_json_count", 0)
            schema_compliant_count = data.get("schema_compliant_count", 0)
            requests_today = data.get("requests_today", 0)

    pipeline_start_time = time.time()

    all_nodes = []
    all_edges = []

    # Load checkpoint if it exists
    last_completed = -1
    if os.path.exists("checkpoint.json"):
        with open("checkpoint.json") as f:
            data = json.load(f)
            last_completed = data.get("last_completed_batch", 0)
            failed_batches = data.get("failed_batches", [])  # Add this
        print(f"Resuming from batch {last_completed + 1:03d}")

    # Load already processed batch files
    import glob
    for filepath in sorted(glob.glob("batch_*.json")):
        with open(filepath) as f:
            data = json.load(f)
            all_nodes.extend(data.get("nodes", []))
            all_edges.extend(data.get("edges", []))
    print(f"Loaded {len(all_nodes):,} nodes and {len(all_edges):,} edges from previous runs")

    CONCURRENT_REQUESTS = 4

    batch_starts = [
        s for s in range(0, len(df), BATCH_SIZE)
        if (s // BATCH_SIZE) + 1 > last_completed
    ]

    for i in tqdm(
        range(0, len(batch_starts), CONCURRENT_REQUESTS),
        desc="Processing batches"
    ):

        current_group = batch_starts[
            i:i + CONCURRENT_REQUESTS
        ]

        tasks = [
            process_batch(start)
            for start in current_group
        ]

        results = await asyncio.gather(*tasks)

        for result in results:

            all_nodes.extend(
                result["nodes"]
            )

            all_edges.extend(
                result["edges"]
            )

            if result["failed"] is not None:
                failed_batches.append(
                    result["failed"]
                )

    total_runtime = time.time() - pipeline_start_time
    print(f"\nTotal runtime: {total_runtime:.2f} seconds")

    total_cost = sum(m.get("batch_cost", 0) for m in batch_metrics)
    print(f"Total cost: ${total_cost:.6f}")

    # Calculate validity metrics first
    if total_requests > 0:
        json_validity = (valid_json_count / total_requests) * 100
        schema_compliance = (schema_compliant_count / total_requests) * 100
    else:
        json_validity = 0.0
        schema_compliance = 0.0
    
    if failed_batches:
        print(f"\nRetrying {len(failed_batches)} failed batches...")
        for start in failed_batches[:]: #iterate over a copy since we are modifying the original list
            result = await process_batch(start)
            if result["failed"] is None:
                all_nodes.extend(result["nodes"])
                all_edges.extend(result["edges"])
                failed_batches.remove(start)
    
    batch_metrics.append({
        "type": "pipeline_summary",
        "total_cost": total_cost,
        "total_runtime_seconds": total_runtime,
        "total_batches": len(batch_metrics),
        "json_validity_pct": json_validity,
        "schema_compliance_pct": schema_compliance
    })

    #Duplicate node ID check
    node_ids = [node.get("id") for node in all_nodes if node.get("id")]
    if len(node_ids) != len(set(node_ids)):
        print("\nWARNING: Duplicate node IDs detected.")
    
    #Save results
    with open("Nodes.json", "w", encoding="utf-8") as f:
        json.dump(all_nodes, f, indent=2, ensure_ascii=False)

    with open("Edges.json", "w", encoding="utf-8") as f:
        json.dump(all_edges, f, indent=2, ensure_ascii=False)
    
    #Summary
    print("\nExtraction Complete")
    print(f"Nodes: {len(all_nodes):,}")
    print(f"Edges: {len(all_edges):,}")
    print(f"Failed batches: {len(failed_batches)}")

    if failed_batches:
        print("Failed batch starts:")
        print(failed_batches)

if __name__ == "__main__":
    asyncio.run(main())

with open("batch_metrics.json", "w", encoding="utf-8") as f:
    json.dump(batch_metrics, f, indent=2)

'''# ============================================================
# NODE DEDUPLICATION
# ============================================================

unique_nodes = {}

for node in all_nodes:

    node_id = node.get("id")

    if node_id:
        unique_nodes[node_id] = node

all_nodes = list(unique_nodes.values())

# ============================================================
# EDGE DEDUPLICATION
# ============================================================

seen_edges = set()

unique_edges = []

for edge in all_edges:

    edge_key = (
        edge.get("source"),
        edge.get("target"),
        edge.get("relation")
    )

    if edge_key not in seen_edges:

        seen_edges.add(edge_key)

        unique_edges.append(edge)

all_edges = unique_edges'''