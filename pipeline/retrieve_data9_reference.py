#gemini_3.1_flash_lite

import pandas as pd
import json
import os
import time
import re
from google import genai
from google.genai import types
from dotenv import load_dotenv


# ============================================================
# CONFIG
# ============================================================

load_dotenv(".env", override=True)

API_KEY = os.getenv("GEMINI_API_KEY")

CSV_FILE = "qa.csv"
OUTPUT_FILE = "retrieval_results10_gt_reference.jsonl"

STATE_FILE = "gemini_batch_state.json"
INPUT_FILE = "gemini_batch_input.jsonl"
FAILED_FILE = "gemini_failed_requests.json"
INCOMPLETE_FILE = "gemini_incomplete_results.json"

MODEL = "models/gemini-3.1-flash-lite"

N_RUNS = 5
BATCH_SIZE = 5000
POLL_SECONDS = 60
MAX_RETRY_BATCHES = 20

TEMPERATURE = 0.7


if not API_KEY:
    raise RuntimeError("GEMINI_API_KEY not found in .env")


# ============================================================
# LOAD DATA AND CLIENT
# ============================================================

df = pd.read_csv(CSV_FILE)

required_columns = {"idx", "prompt", "question"}
missing_columns = required_columns - set(df.columns)

if missing_columns:
    raise ValueError(
        f"CSV is missing columns: {sorted(missing_columns)}"
    )

if df["idx"].isna().any():
    raise ValueError("CSV contains missing idx values.")

df["idx"] = df["idx"].astype(str)

if df["idx"].duplicated().any():
    duplicates = df.loc[
        df["idx"].duplicated(keep=False), "idx"
    ].unique().tolist()
    raise ValueError(f"Duplicate idx values: {duplicates[:20]}")

client = genai.Client(api_key=API_KEY)

print(f"Loaded {len(df)} questions.")


# ============================================================
# PROMPT
# ============================================================

PROMPT = """
You are generating retrieval queries for a legal knowledge graph.

- The knowledge graph was built from explanatory legal text, not fact patterns.
- Given a fact pattern, infer the canonical legal nodes that are most likely to appear in the relevant knowledge graph.
- Do not merely extract nouns or people mentioned in the fact pattern.
- Identify the governing legal concepts, including:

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

Use the same node types as the knowledge graph.

Return the 5-10 most relevant canonical legal nodes.
Prioritize nodes most likely to match the knowledge graph.
Do not list every potentially related legal concept.

Return JSON with this structure:
{
  "entities": [
    {
      "name": "example",
      "type": "LEGAL_RULE"
    }
  ]
}
"""


VALID_TYPES = {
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
    "LEGAL_REGULATION",
}

RESPONSE_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "entities": {
            "type": "ARRAY",
            "minItems": 5,
            "maxItems": 10,
            "items": {
                "type": "OBJECT",
                "properties": {
                    "name": {"type": "STRING"},
                    "type": {"type": "STRING", "enum": sorted(VALID_TYPES)},
                },
                "required": ["name", "type"],
            },
        }
    },
    "required": ["entities"],
}


# ============================================================
# EXISTING RESULTS
# ============================================================

def load_existing_results():
    results = {}

    if not os.path.exists(OUTPUT_FILE):
        return results

    with open(OUTPUT_FILE, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue

            record = json.loads(line)
            idx = str(record["idx"])

            # Preserve explicit run numbers and gaps.
            runs = record.get("runs", [])
            run_map = {
                run["run"]: {"entities": run["entities"]}
                for run in runs
            }

            results[idx] = [
                run_map.get(n)
                for n in range(1, N_RUNS + 1)
            ]

    return results


all_results = load_existing_results()


def save_all_results():
    temp_file = OUTPUT_FILE + ".tmp"

    with open(temp_file, "w", encoding="utf-8") as f:
        for _, row in df.iterrows():
            idx = str(row["idx"])
            results = all_results.get(idx, [])

            record = {
                "idx": idx,
                "metadata": {
                    "model": MODEL,
                    "temperature": TEMPERATURE
                },
                "runs": [
                    {
                        "run": run_number,
                        "entities": result["entities"]
                    }
                    for run_number, result in enumerate(results, start=1)
                    if result is not None
                ]
            }

            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    os.replace(temp_file, OUTPUT_FILE)


# ============================================================
# REQUEST IDENTIFIERS
# ============================================================

def make_custom_id(idx, run_number):
    # Base64 is avoided; use a reversible safe ID mapping instead.
    # CSV idx values must be unique.
    safe_idx = re.sub(r"[^a-zA-Z0-9_-]", "_", str(idx))

    # Keep the identifier compact while avoiding truncation.
    if len(safe_idx) > 40:
        import hashlib
        safe_idx = hashlib.sha256(
            str(idx).encode("utf-8")
        ).hexdigest()[:24]

    return f"{safe_idx}__run_{run_number}"


def build_id_map():
    mapping = {}

    for idx in df["idx"]:
        for run_number in range(N_RUNS):
            custom_id = make_custom_id(idx, run_number)

            if custom_id in mapping and mapping[custom_id][0] != idx:
                raise ValueError(
                    f"Request ID collision: {custom_id}"
                )

            mapping[custom_id] = (idx, run_number)

    return mapping


ID_MAP = build_id_map()


# ============================================================
# VALIDATE MODEL OUTPUT
# ============================================================

def parse_model_output(text):
    parsed = json.loads(text)

    if not isinstance(parsed, dict) or not isinstance(parsed.get("entities"), list):
        raise ValueError("Output must be an object with an 'entities' list.")

    clean = []
    seen = set()
    for e in parsed["entities"]:
        if not isinstance(e, dict):
            continue
        name = e.get("name")
        if not isinstance(name, str) or not name.strip():
            continue
        if e.get("type") not in VALID_TYPES:
            continue
        key = (name.strip().lower(), e["type"])
        if key in seen:
            continue
        seen.add(key)
        clean.append({"name": name.strip(), "type": e["type"]})

    if not clean:
        raise ValueError("No valid entities after filtering.")

    return {"entities": clean}

# ============================================================
# BATCH STATE
# ============================================================

def save_state(batch_name, requests, retry_number):
    state = {
        "batch_name": batch_name,
        "requests": requests,
        "retry_number": retry_number,
    }

    temp_file = STATE_FILE + ".tmp"

    with open(temp_file, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)

    os.replace(temp_file, STATE_FILE)


def load_state():
    if not os.path.exists(STATE_FILE):
        return None

    with open(STATE_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


def delete_state():
    if os.path.exists(STATE_FILE):
        os.remove(STATE_FILE)


# ============================================================
# CREATE JSONL INPUT FILE
# ============================================================

def write_input_file(requests):
    with open(INPUT_FILE, "w", encoding="utf-8") as f:
        for request in requests:
            f.write(json.dumps(request, ensure_ascii=False) + "\n")


# ============================================================
# PROCESS A COMPLETED BATCH
# ============================================================

def process_completed_batch(batch_job, submitted_requests):
    if batch_job.dest is None or not batch_job.dest.file_name:
        raise RuntimeError(
            "Completed batch has no output file. "
            "Inspect the batch job before retrying."
        )

    content = client.files.download(
        file=batch_job.dest.file_name
    )

    if isinstance(content, bytes):
        content = content.decode("utf-8")

    submitted_map = {
        item["key"]: item for item in submitted_requests
    }

    successes = {}
    failures = []

    for line_number, line in enumerate(content.splitlines(), start=1):
        if not line.strip():
            continue

        try:
            item = json.loads(line)

            # Gemini JSONL file output identifies requests by key.
            custom_id = item.get("key")

            if custom_id not in submitted_map:
                print(f"WARNING: Unknown key on output line {line_number}")
                continue

            if item.get("error"):
                print(f"Request failed: {custom_id}: {item['error']}")
                failures.append(submitted_map[custom_id])
                continue

            response = item.get("response")

            if not response:
                print(f"Missing response: {custom_id}")
                failures.append(submitted_map[custom_id])
                continue

            candidates = response.get("candidates", [])
            if not candidates:
                print(f"No candidates: {custom_id}")
                failures.append(submitted_map[custom_id])
                continue

            parts = candidates[0].get("content", {}).get("parts", [])
            text_parts = [
                part["text"] for part in parts
                if isinstance(part, dict) and "text" in part
            ]

            if not text_parts:
                print(f"No text returned: {custom_id}")
                failures.append(submitted_map[custom_id])
                continue

            parsed = parse_model_output("\n".join(text_parts))

            idx, run_number = ID_MAP[custom_id]
            successes.setdefault(idx, {})[run_number] = parsed

        except Exception as exc:
            print(f"ERROR parsing output line {line_number}: {exc}")

            # Recover the key if possible, then retry only that request.
            try:
                custom_id = json.loads(line).get("key")
                if custom_id in submitted_map:
                    failures.append(submitted_map[custom_id])
            except Exception:
                pass

    # Merge in run order. Existing runs are never overwritten.
        # Merge results. Fill only None slots.
    for idx, run_results in successes.items():
        current = all_results.setdefault(idx, [None] * N_RUNS)
        if len(current) < N_RUNS:
            current.extend([None] * (N_RUNS - len(current)))
        for run_number, parsed in run_results.items():
            if current[run_number] is None:
                current[run_number] = parsed

    save_all_results()

    # If a gap exists, retain the missing slot so a subsequent
    # execution can identify and fill it correctly.
    print(f"Saved results to {OUTPUT_FILE}")
    print(f"Successful requests: {sum(len(x) for x in successes.values())}")
    print(f"Requests to retry: {len(failures)}")

    return failures


# ============================================================
# RETRY ONLY MISSING RUNS
# ============================================================

def build_missing_requests_precise():
    requests = []

    for _, row in df.iterrows():
        idx = str(row["idx"])
        existing = all_results.get(idx, [])

        prompt_parts = [
            str(row["prompt"]) if pd.notna(row["prompt"]) else "",
            str(row["question"]) if pd.notna(row["question"]) else "",
        ]

        fact_pattern = "\n\n".join(
            part for part in prompt_parts if part.strip()
        )

        for run_number in range(N_RUNS):
            if run_number < len(existing) and existing[run_number] is not None:
                continue

            full_prompt = (
                f"{PROMPT}\n\nFact Pattern:\n{fact_pattern}"
            )

            requests.append({
                "key": make_custom_id(idx, run_number),
                "request": {
                    "contents": [{
                        "role": "user",
                        "parts": [{"text": full_prompt}]
                    }],
                    "generation_config": {
                        "response_mime_type": "application/json",
                        "response_schema": RESPONSE_SCHEMA,
                        "temperature": TEMPERATURE,
                    },
                },
            })

    return requests


# ============================================================
# INITIAL STATUS / DRY RUN
# ============================================================

print("\nCHECKING EXISTING RESULTS")

counts = {n: 0 for n in range(N_RUNS + 1)}

for idx in df["idx"]:
    count = sum(r is not None for r in all_results.get(str(idx), []))
    if count > N_RUNS:
        raise RuntimeError(f"{idx} has more than {N_RUNS} runs.")
    counts[count] += 1

for n in range(N_RUNS + 1):
    print(f"{n}/{N_RUNS} results: {counts[n]} questions")

requests = build_missing_requests_precise()
print(f"\nRequests to process: {len(requests)}")

for request in requests[:20]:
    print(request["key"])


# ============================================================
# MAIN BATCH LOOP
# ============================================================

state = load_state()
retry_number = 0

if state:
    batch_name = state["batch_name"]
    submitted_requests = state["requests"]
    retry_number = state.get("retry_number", 0)
    print(f"\nResuming batch: {batch_name}")
else:
    batch_name = None
    submitted_requests = None

while True:

    if batch_name is not None:
        print(f"\nPolling batch: {batch_name}")

        while True:
            batch_job = client.batches.get(name=batch_name)
            batch_state = batch_job.state.name
            print(f"Status: {batch_state}")

            terminal_states = {
                "JOB_STATE_SUCCEEDED",
                "JOB_STATE_FAILED",
                "JOB_STATE_CANCELLED",
                "JOB_STATE_EXPIRED",
            }

            if batch_state in terminal_states:
                break

            time.sleep(POLL_SECONDS)

        if batch_state == "JOB_STATE_SUCCEEDED":
            failed_requests = process_completed_batch(
                batch_job, submitted_requests
            )
        else:
            print(f"Batch ended with state {batch_state}")
            print(f"Batch error: {batch_job.error}")
            failed_requests = submitted_requests

        delete_state()
        batch_name = None
        submitted_requests = None

        if failed_requests:
            retry_number += 1

            if retry_number > MAX_RETRY_BATCHES:
                with open(FAILED_FILE, "w", encoding="utf-8") as f:
                    json.dump(
                        failed_requests, f,
                        ensure_ascii=False, indent=2
                    )
                raise RuntimeError(
                    f"Maximum retries exceeded. See {FAILED_FILE}"
                )

            requests_to_submit = failed_requests
        else:
            requests_to_submit = build_missing_requests_precise()

    else:
        requests_to_submit = build_missing_requests_precise()

    if not requests_to_submit:
        print("\nNO REQUESTS REMAINING")
        break

    current_requests = requests_to_submit[:BATCH_SIZE]

    print(f"\nCreating batch with {len(current_requests)} requests")

    write_input_file(current_requests)

    uploaded_file = client.files.upload(
        file=INPUT_FILE,
        config=types.UploadFileConfig(
            display_name="legal-entity-extraction-input",
            mime_type="jsonl",
        ),
    )

    print(f"Uploaded input: {uploaded_file.name}")

    # Submit once. Save the returned job name immediately.
    batch_job = client.batches.create(
        model=MODEL,
        src=uploaded_file.name,
        config={
            "display_name": "legal-entity-extraction-batch",
        },
    )

    batch_name = batch_job.name
    submitted_requests = current_requests

    save_state(batch_name, current_requests, retry_number)

    print(f"Created batch: {batch_name}")
    print(f"State saved to {STATE_FILE}")


# ============================================================
# FINAL VERIFICATION
# ============================================================

print("\nFINAL VERIFICATION")

final_counts = {n: 0 for n in range(N_RUNS + 1)}
incomplete = []

for idx in df["idx"]:
    idx = str(idx)
    results = all_results.get(idx, [])
    count = sum(result is not None for result in results)

    if count in final_counts:
        final_counts[count] += 1

    if count != N_RUNS:
        incomplete.append({
            "idx": idx,
            "completed_runs": count,
            "expected_runs": N_RUNS,
        })

for n in range(N_RUNS + 1):
    print(f"{n}/{N_RUNS} results: {final_counts[n]} questions")

if incomplete:
    with open(INCOMPLETE_FILE, "w", encoding="utf-8") as f:
        json.dump(incomplete, f, ensure_ascii=False, indent=2)

    print(f"Incomplete questions saved to {INCOMPLETE_FILE}")
else:
    print("SUCCESS: Every question has exactly 5 results.")

save_all_results()
print(f"Finished. Results saved to {OUTPUT_FILE}")
