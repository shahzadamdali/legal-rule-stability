# Llama_4_scout

import pandas as pd
import json
import os
import time
import re
from huggingface_hub import InferenceClient
from jsonschema import Draft202012Validator
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Lock
from dotenv import load_dotenv


# ============================================================
# CONFIG
# ============================================================

load_dotenv(".env", override=True)

API_KEY = os.getenv("HUGGING_FACE_TOKEN")

CSV_FILE = "qa.csv"
OUTPUT_FILE = "retrieval_results13_gt_reference.jsonl"

STATE_FILE = "llama4scout_batch_state.json"
INPUT_FILE = "llama4scout_batch_input.jsonl"
FAILED_FILE = "llama4scout_failed_requests.json"
INCOMPLETE_FILE = "llama4scout_incomplete_results.json"

MODEL = "meta-llama/Llama-4-Scout-17B-16E-Instruct"

N_RUNS = 5
BATCH_SIZE = 5000
POLL_SECONDS = 60
MAX_RETRY_BATCHES = 20

TEMPERATURE = 0.7

MAX_WORKERS = 5       # Start conservatively
MAX_RETRIES = 5        # Retries per request
SAVE_EVERY = 10        # Save after this many successful requests

save_lock = Lock()

if not API_KEY:
    raise RuntimeError("HUGGING_FACE_TOKEN not found in .env")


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

client = InferenceClient(
    provider="novita",
    api_key=API_KEY,
)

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
    "type": "object",
    "properties": {
        "entities": {
            "type": "array",
            "minItems": 5,
            "maxItems": 10,
            "items": {
                "type": "object",
                "properties": {
                    "name": {
                        "type": "string",
                    },
                    "type": {
                        "type": "string",
                        "enum": sorted(VALID_TYPES),
                    },
                },
                "required": ["name", "type"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["entities"],
    "additionalProperties": False,
}

SCHEMA_VALIDATOR = Draft202012Validator(RESPONSE_SCHEMA)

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
    text = text.strip()

    # Remove Markdown code fences if present.
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)

    parsed = json.loads(text)

    # Validate the original response against the entire schema.
    errors = sorted(
        SCHEMA_VALIDATOR.iter_errors(parsed),
        key=lambda error: list(error.path),
    )

    if errors:
        details = "; ".join(
            f"{list(error.path)}: {error.message}"
            for error in errors
        )
        raise ValueError(f"Schema validation failed: {details}")

    # Normalize whitespace and remove duplicate entities.
    clean = []
    seen = set()

    for entity in parsed["entities"]:
        name = entity["name"].strip()
        entity_type = entity["type"]

        if not name:
            raise ValueError("Entity name cannot be empty.")

        key = (name.casefold(), entity_type)

        if key in seen:
            raise ValueError(
                f"Duplicate entity: {name!r} ({entity_type})"
            )

        seen.add(key)
        clean.append({
            "name": name,
            "type": entity_type,
        })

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
# RUN SINGLE REQUEST
# ============================================================

def run_single_request(request):
    custom_id = request["key"]

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            completion = client.chat.completions.create(
                model=MODEL,
                messages=[
                    {
                        "role": "user",
                        "content": request["prompt"],
                    }
                ],
#                response_format={
#                    "type": "json_schema",
#                    "json_schema": {
#                        "name": "legal_entities",
#                        "description": (
#                            "Canonical legal knowledge graph nodes "
#                            "inferred from a legal fact pattern."
#                        ),
#                        "schema": RESPONSE_SCHEMA,
#                        "strict": True,
#                    },
#               },
                temperature=TEMPERATURE,
                max_tokens=2048,
            )

            output_text = completion.choices[0].message.content

            if not output_text:
                raise ValueError("Model returned empty output.")

            parsed = parse_model_output(output_text)

            return {
                "success": True,
                "key": custom_id,
                "idx": request["idx"],
                "run_number": request["run_number"],
                "result": parsed,
            }

        except Exception as exc:
            print(
                f"Attempt {attempt}/{MAX_RETRIES} failed "
                f"for {custom_id}: {exc}"
            )

            if attempt < MAX_RETRIES:
                wait_seconds = min(2 ** (attempt - 1), 30)
                time.sleep(wait_seconds)

    return {
        "success": False,
        "key": custom_id,
        "idx": request["idx"],
        "run_number": request["run_number"],
        "prompt": request["prompt"],
    }

# ============================================================
# RETRY ONLY MISSING RUNS
# ============================================================

def build_missing_requests_precise():
    requests = []

    for _, row in df.iterrows():
        idx = str(row["idx"])
        existing = all_results.get(idx, [])

        prompt_parts = [
            str(row["prompt"])
            if pd.notna(row["prompt"]) else "",
            str(row["question"])
            if pd.notna(row["question"]) else "",
        ]

        fact_pattern = "\n\n".join(
            part for part in prompt_parts if part.strip()
        )

        full_prompt = (
            f"{PROMPT}\n\n"
            f"Fact Pattern:\n{fact_pattern}\n\n"
            "Return only a valid JSON object. "
            "Include 5-10 entities, each with a name and a type "
            "from the allowed legal node types."
        )

        for run_number in range(N_RUNS):
            if (
                run_number < len(existing)
                and existing[run_number] is not None
            ):
                continue

            requests.append({
                "key": make_custom_id(idx, run_number),
                "idx": idx,
                "run_number": run_number,
                "prompt": full_prompt,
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
# MAIN BATCH LOOP (CONCURRENT INFERENCE)
# ============================================================

requests = build_missing_requests_precise()

total_requests = len(requests)

print(f"\nRequests to process: {total_requests}")
print(f"Concurrent workers: {MAX_WORKERS}")

if total_requests == 0:
    print("No missing requests. All results already exist.")

failed_requests = []
completed_count = 0
successful_count = 0

# Process requests in scheduling chunks to avoid creating
# an excessive number of futures for very large datasets.
CHUNK_SIZE = 500

for chunk_start in range(0, total_requests, CHUNK_SIZE):

    chunk = requests[chunk_start:chunk_start + CHUNK_SIZE]

    print(
        f"\nStarting request chunk "
        f"{chunk_start + 1}-"
        f"{chunk_start + len(chunk)} "
        f"of {total_requests}"
    )

    with ThreadPoolExecutor(
        max_workers=MAX_WORKERS
    ) as executor:

        future_to_request = {
            executor.submit(run_single_request, request): request
            for request in chunk
        }

        for future in as_completed(future_to_request):

            request = future_to_request[future]
            custom_id = request["key"]

            try:
                outcome = future.result()

            except Exception as exc:
                # Defensive handling for unexpected worker errors.
                outcome = {
                    "success": False,
                    "key": custom_id,
                    "idx": request["idx"],
                    "run_number": request["run_number"],
                    "prompt": request["prompt"],
                    "error": str(exc),
                }

            completed_count += 1

            if outcome["success"]:

                idx = outcome["idx"]
                run_number = outcome["run_number"]
                parsed = outcome["result"]

                current = all_results.setdefault(
                    idx, [None] * N_RUNS
                )

                if len(current) < N_RUNS:
                    current.extend(
                        [None] * (N_RUNS - len(current))
                    )

                # Never overwrite a previously saved run.
                if current[run_number] is None:
                    current[run_number] = parsed

                successful_count += 1

                print(
                    f"[{completed_count}/{total_requests}] "
                    f"SUCCESS: idx={idx}, "
                    f"run={run_number + 1}, "
                    f"entities={len(parsed['entities'])}"
                )

            else:
                failed_requests.append(outcome)

                print(
                    f"[{completed_count}/{total_requests}] "
                    f"FAILED: {custom_id}"
                )

                # Persist failures immediately.
                with open(
                    FAILED_FILE, "w", encoding="utf-8"
                ) as f:
                    json.dump(
                        failed_requests,
                        f,
                        ensure_ascii=False,
                        indent=2,
                    )

            # Save successful results periodically.
            if completed_count % SAVE_EVERY == 0:
                save_all_results()
                print(
                    f"Checkpoint saved: "
                    f"{successful_count} successful requests."
                )

    # Save after each chunk as well.
    save_all_results()

print("\nCONCURRENT INFERENCE FINISHED")

print(f"Requests processed: {completed_count}")
print(f"Successful requests: {successful_count}")
print(f"Failed requests: {len(failed_requests)}")

if failed_requests:
    with open(FAILED_FILE, "w", encoding="utf-8") as f:
        json.dump(
            failed_requests,
            f,
            ensure_ascii=False,
            indent=2,
        )

    print(f"Failed requests saved to {FAILED_FILE}")
else:
    print("All requests completed successfully.")

save_all_results()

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


# ============================================================
# EXPORT FAILED IDX AND MODEL OUTPUTS
# ============================================================

FAILED_TEXT_FILE = "failed_idx_outputs.txt"

with open(FAILED_TEXT_FILE, "w", encoding="utf-8") as f:

    for item in failed_requests:
        f.write(f"IDX: {item['idx']}\n")
        f.write(f"Output Response:\n{item.get('output', '')}\n")
        f.write("-" * 80 + "\n")

print(f"Failed outputs saved to {FAILED_TEXT_FILE}")
