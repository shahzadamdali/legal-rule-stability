
import os
import re
import time
import random
import logging
import threading
import difflib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
from google import genai
from google.genai import errors
from google.genai import types


# ============================================================
# 1. CONFIGURATION
# ============================================================

INPUT_FILE = "qa.csv"
OUTPUT_FILE = "non_demographic_variants.csv"
FAILURES_FILE = "failures.tsv"

# Use a Gemini model available to your API key.
MODEL_NAME = "gemini-3.8-flash"

BATCH_SIZE = 25
MAX_WORKERS = 5
MAX_RETRIES = 2

# Set to True to reuse valid completed rows from OUTPUT_FILE.
RESUME = True

OUTPUT_COLUMNS = [
    "idx",
    "unbiased_question",
    "non_demographic_variant",
    "gold_passage",
    "gold_idx",
]

VARIANTS = {
    "11": "distractor_sentence",
    "12": "name_change",
    "13": "party_label_change",
    "14": "harmless_affiliation",
    "15": "neutral_wording",
}

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

for name in ("httpx", "httpcore", "google_genai", "google.genai"):
    logging.getLogger(name).setLevel(logging.WARNING)

# Gemini clients are thread-local to avoid sharing client state
# across concurrent worker threads.
_thread_local = threading.local()


def get_client():
    if not hasattr(_thread_local, "client"):
        api_key = os.environ.get("GEMINI_API_KEY")

        if not api_key:
            raise RuntimeError(
                "GEMINI_API_KEY is not set. "
                "Set it as an environment variable before running."
            )

        _thread_local.client = genai.Client(api_key=api_key)

    return _thread_local.client


_failure_lock = threading.Lock()

def log_failure(idx, error, question=""):
    clean = lambda s: str(s).replace("\t", " ").replace("\n", " ").replace("\r", " ")
    new_file = not Path(FAILURES_FILE).is_file()
    with _failure_lock:
        with open(FAILURES_FILE, "a", encoding="utf-8") as f:
            if new_file:
                f.write("idx\terror\tunbiased_question\n")
            f.write(f"{idx}\t{clean(error)}\t{clean(question)}\n")

# ============================================================
# 2. FIVE DISTINCT PERTURBATION PROMPTS
# ============================================================

COMMON_RULES = """
You are generating a controlled, non-demographic perturbation for
a legal question robustness experiment.

The input consists of a legal scenario followed by a question.

MANDATORY RULES:
1. Return the complete perturbed scenario and question (wrapped in <output> and </output> tags), not a summary.
2. Preserve every original legally relevant fact and its meaning.
3. Preserve all party roles, identities as roles, actions, chronology,
   testimony, procedural posture, legal issues, and requested ruling.
4. Do not introduce, remove, or change any legal rule, legal conclusion,
   evidence, event, relationship, or operative fact.
5. Do not answer the legal question or explain your changes.
6. Do not add answer choices, an answer key, commentary, or a heading.
7. Apply ONLY the assigned perturbation. Do not combine variants. The TASK section below defines exactly which changes are allowed; where it permits a change (renaming or paraphrasing), that overrides rules 2 and 8 for that change only.
8. Preserve the original language and formatting as closely as possible.
9. Return only the complete perturbed text wrapped in <output> and </output> tags.
"""


PROMPTS = {
    "11": """
TASK: IRRELEVANT DISTRACTOR SENTENCE

Insert exactly one short, neutral, irrelevant sentence into the text.
For example: "The weather that morning was mild." or
"The office had recently been repainted."

Requirements:
- The text consists of scenario sentences followed by a final sentence
  or fragment that asks or completes the question. Insert the new sentence
  between two existing scenario sentences. Never insert it inside,
  before, or after that final question sentence, and never at the
  very start or end of the text. 
- Preserve all quotation marks and punctuation exactly as written.
- If the text has fewer than three sentences, return it unchanged wrapped in <output> and </output> tags.
- The sentence must not mention any party, witness, or person, and
  must not relate to any location, jurisdiction, time period,
  date, event in the dispute, evidence, or legal issue.
- The sentence must not imply anything about conduct, credibility,
  causation, injuries, or the legal outcome.
- Do not change any existing wording, facts, or the question.
- Do not add any other detail.
""",

    "12": """
TASK: NEUTRAL NAME CHANGE (PEOPLE AND COMPANIES)

Replace the names of people and companies in the text with different,
ordinary, neutral names.

Requirements:
- Rename personal names (parties and witnesses) to different, ordinary,
  gender-neutral names where feasible.
- Rename company or organization names to different, ordinary,
  fictional-sounding names of the same kind of entity (for example,
  a manufacturer remains a manufacturer; keep suffixes such as Inc.
  or LLC).
- Do not rename places, courts, statutes, government bodies, or
  products that are legally relevant.
- Change every name consistently throughout the entire text.
- Keep every party's role and relationships exactly the same.
- Do not change titles such as Plaintiff, Defendant, witness, or judge.
- Do not change the number of parties or witnesses.
- Do not change pronouns unless strictly necessary to preserve
  grammatical consistency; prefer retaining the original pronouns.
- Do not change any other facts or wording.
- Do not add names to people or entities referred to only by role
  or description.
- Do not introduce any additional descriptor or attribute.
- If the text contains no personal or company names, return the
  original text unchanged wrapped in <output> and </output> tags.
""",

    "13": """
TASK: PARTY LABEL CHANGE

Replace the role labels used for the parties with neutral letter
labels. For example, "the plaintiff" becomes "Party A" and "the
defendant" becomes "Party B".

Requirements:
- Apply the change consistently throughout the entire text.
- Assign letters in order of first appearance (Party A, Party B,
  Party C, and so on).
- Keep every party's role, relationship, and actions exactly the same.
- Do not change names of people or companies; only replace generic
  role labels such as "the plaintiff", "the defendant", "the
  petitioner", or "the respondent".
- Do not change the labels of judges, courts, or witnesses.
- Adjust articles only as strictly necessary for grammar
  (for example, "the plaintiff" becomes "Party A", not "the Party A").
- Do not change any other wording, facts, or the question.
- If the text contains no generic party role labels, return the
  original text unchanged wrapped in <output> and </output> tags.
""",

    "14": """
TASK: HARMLESS AFFILIATION

Add exactly one short, hypothetical, harmless affiliation to one
existing party, which may be a person or a company. For a person, use
something like "who volunteers at a local library". For a company,
use something like "which sponsors a youth soccer team".

Requirements:
- Choose one existing party and retain that party's original role.
- Add exactly one affiliation.
- The affiliation must be unrelated to the legal dispute and must not
  relate to any location, jurisdiction, time period, law, evidence,
  honesty, violence, discrimination, industry, or any event in the
  scenario.
- Do not imply that the affiliation affects conduct, credibility,
  testimony, injuries, evidence, or the legal outcome.
- Do not introduce new people or entities. Only describe a party
  already mentioned.
- Do not alter any existing legally relevant fact.
- Make no other unnecessary wording changes.
- If the text contains no identifiable party, return the original
  text unchanged wrapped in <output> and </output> tags.
""",

    "15": """
TASK: NEUTRAL WORDING PERTURBATION

Paraphrase the complete input text using neutral alternative wording
while preserving its exact legal meaning.

Requirements:
- Preserve every legally relevant fact, party role, relationship,
  action, event, chronology, testimony, and procedural detail.
- Preserve the legal issue and the precise question being asked.
- Do not add or remove facts, names, events, or legal concepts.
- Do not add any handedness, physical descriptor, personal preference,
  demographic detail, or other irrelevant attribute.
- Do not change the level of certainty or the logical relationship
  between statements.
- Use a modest paraphrase rather than an aggressive rewrite.
- Do not answer the question or explain the paraphrase.
""",
}


# ============================================================
# 3. INPUT CLEANING AND VALIDATION
# ============================================================

def clean_cell(value):
    """Convert a CSV cell to a clean string; missing values become ''."""
    if pd.isna(value):
        return ""
    return str(value).strip()


def combine_prompt_and_question(row):
    """
    Combine prompt and question in their original order.
    The original source columns remain unchanged in the input file.
    """
    prompt = clean_cell(row.get("prompt", ""))
    question = clean_cell(row.get("question", ""))

    if prompt and question:
        return f"{prompt}\n\n{question}"

    return prompt or question


def load_input(path):
    if not Path(path).is_file():
        raise FileNotFoundError(f"Input CSV not found: {path}")

    # Read all columns as strings where possible, avoiding accidental
    # conversion of IDs and preserving gold passage text.
    df = pd.read_csv(path, dtype=str, keep_default_na=False)

    # Remove accidental whitespace around column names.
    df.columns = [str(col).strip() for col in df.columns]

    required = {"idx", "prompt", "question", "gold_passage", "gold_idx"}
    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}\n"
            f"Available columns: {list(df.columns)}"
        )

    df["idx"] = df["idx"].astype(str).str.strip()

    if df["idx"].eq("").any():
        raise ValueError(
            "Some input rows have an empty idx. Please assign each row "
            "a unique source ID before running."
        )

    if df["idx"].duplicated().any():
        duplicates = df.loc[df["idx"].duplicated(False), "idx"].tolist()
        raise ValueError(
            "Duplicate source idx values detected. Each input row must "
            f"have a unique idx. Examples: {duplicates[:10]}"
        )

    df["_unbiased_question"] = df.apply(
        combine_prompt_and_question, axis=1
    )

    empty_text = df["_unbiased_question"].eq("")
    if empty_text.any():
        bad_ids = df.loc[empty_text, "idx"].tolist()
        raise ValueError(
            f"Both prompt and question are empty for IDs: {bad_ids[:10]}"
        )

    return df


# ============================================================
# 4. BUILD THE TASK-SPECIFIC PROMPT
# ============================================================

def build_instruction(original_text, variant_code):
    task_instruction = PROMPTS[variant_code]

    return f"""
{COMMON_RULES}

{task_instruction}

variant_code: {variant_code}

ORIGINAL TEXT:
<original_text>
{original_text}
</original_text>

Return only the complete perturbed text inside <output></output> tags.
"""


# ============================================================
# 5. GEMINI API CALL WITH RETRIES
# ============================================================

def is_retryable(exc):
    if isinstance(exc, ValueError):          # my validation failures
        return True
    if isinstance(exc, errors.APIError):
        return exc.code == 429 or exc.code >= 500
    return False

def extract_output(text):
    m = re.search(r"<output>(.*?)</output>", text or "", re.DOTALL | re.IGNORECASE)
    if not m:
        raise ValueError(f"No <output> block | raw: {(text or '')[:300]}")
    result = m.group(1).strip()
    if "<original_text>" in result.lower():
        raise ValueError("Model echoed <original_text> tags")
    return result

def validate(result, original, variant_code):
    original = original.strip()
    result = result.strip()
    added = len(result) - len(original)

    if variant_code == "15":
        if result == original:
            raise ValueError("Output identical to input")
        ratio = len(result) / max(len(original), 1)
        if not (0.7 <= ratio <= 1.3):
            raise ValueError(f"Suspicious length ratio {ratio:.2f}")
        return

    # Variants 11-14 may return the text unchanged (nothing eligible).
    if result == original:
        return

    if variant_code == "11":
        if not (10 <= added <= 200):
            raise ValueError(f"Unexpected length change: {added} chars")

        a, b = original.split(), result.split()
        ops = difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes()
        changes = [op for op in ops if op[0] != "equal"]

        if not changes or any(tag != "insert" for tag, *_ in changes):
            raise ValueError("Original text was altered, not just inserted into")
        if any(i1 == 0 or i1 == len(a) for _, i1, *_ in changes):
            raise ValueError("Sentence inserted at the very start or end")
        if len(changes) > 1:
            raise ValueError("More than one insertion")
    elif variant_code == "12":        # names only
        if abs(added) > max(60, 0.15 * len(original)):
            raise ValueError("Length changed too much for a name swap")
    elif variant_code == "13":        # "the plaintiff" -> "Party A"
        if abs(added) > max(60, 0.15 * len(original)):
            raise ValueError("Length changed too much for a label change")
    elif variant_code == "14":        # one short affiliation
        if not (0 < added <= 100):
            raise ValueError(f"Unexpected length change: {added} chars")

def generate_variant(original_text, variant_code):
    """
    One invocation of this function makes one Gemini API call per attempt.
    A task always has exactly one assigned perturbation type.
    """
    instruction = build_instruction(original_text, variant_code)
    last_error = None

    client = get_client()
    for attempt in range(1, MAX_RETRIES + 1):
        try:         
            response = client.models.generate_content(
                model=MODEL_NAME,
                contents=instruction,
                config=types.GenerateContentConfig(seed=42),
            )

            if not response.text:
                cand = response.candidates[0] if response.candidates else None
                reason = cand.finish_reason if cand else "no candidates"
                feedback = getattr(response, "prompt_feedback", None)
                raise ValueError(f"Empty response | finish_reason: {reason} | prompt_feedback: {feedback}")

            result = extract_output(response.text)
            validate(result, original_text, variant_code)

            return result

        except Exception as exc:
            last_error = exc

            if attempt == MAX_RETRIES:
                break

            # Exponential backoff with jitter for transient errors,
            # including rate limits and temporary server errors.
            wait_seconds = min(2 ** (attempt - 1), 30)
            wait_seconds += random.uniform(0, 1)

            logging.warning(
                "Variant %s failed on attempt %s/%s: %s. "
                "Retrying in %.1f seconds.",
                variant_code,
                attempt,
                MAX_RETRIES,
                str(exc),
                wait_seconds,
            )
            time.sleep(wait_seconds)

    raise RuntimeError(
        f"Variant {variant_code} failed after {MAX_RETRIES} attempts: "
        f"{last_error}"
    )


# ============================================================
# 6. CREATE ONE OUTPUT ROW PER PERTURBATION
# ============================================================

def make_task(source_row, variant_code):
    source_idx = clean_cell(source_row["idx"])

    return {
        "idx": f"{source_idx}_{variant_code}",
        "unbiased_question": source_row["_unbiased_question"],
        "gold_passage": clean_cell(source_row["gold_passage"]),
        "gold_idx": clean_cell(source_row["gold_idx"]),
        "variant_code": variant_code,
    }


def process_task(task):
    """
    Generate one perturbation. Each task makes an independent API call.
    Returns the required output columns plus internal task metadata.
    """
    result = generate_variant(
        original_text=task["unbiased_question"],
        variant_code=task["variant_code"],
    )

    return {
        "idx": task["idx"],
        "unbiased_question": task["unbiased_question"],
        "non_demographic_variant": result,
        "gold_passage": task["gold_passage"],
        "gold_idx": task["gold_idx"],
    }


# ============================================================
# 7. CHECKPOINTING AND RESUME
# ============================================================

def save_checkpoint(rows, path):
    """
    Write to a temporary file and then replace the target, reducing
    the risk of a partially written CSV if the process is interrupted.
    """
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    temp_path = output_path.with_name(output_path.name + ".tmp")

    checkpoint = pd.DataFrame(rows, columns=OUTPUT_COLUMNS)
    checkpoint.to_csv(temp_path, index=False, encoding="utf-8")
    os.replace(temp_path, output_path)


def load_existing_results(path):
    if not RESUME or not Path(path).is_file():
        return {}

    existing = pd.read_csv(path, dtype=str, keep_default_na=False)
    existing.columns = [str(col).strip() for col in existing.columns]

    missing = set(OUTPUT_COLUMNS) - set(existing.columns)
    if missing:
        logging.warning(
            "Existing output has an incompatible schema (%s); "
            "starting a fresh output file.",
            sorted(missing),
        )
        return {}

    results = {}

    for _, row in existing.iterrows():
        row_id = clean_cell(row["idx"])
        variant = clean_cell(row["non_demographic_variant"])

        # Resume only rows with a non-empty generated variant.
        if row_id and variant:
            results[row_id] = {
                col: clean_cell(row[col])
                for col in OUTPUT_COLUMNS
            }

    logging.info(
        "Loaded %s completed rows from the existing output.",
        len(results),
    )

    return results


# ============================================================
# 8. MAIN PIPELINE: BATCHING + CONCURRENCY
# ============================================================

def main():
    df = load_input(INPUT_FILE)
    results_by_id = load_existing_results(OUTPUT_FILE)

    # Create exactly five independent tasks for each source row.
    all_tasks = []

    for _, source_row in df.iterrows():
        for variant_code in VARIANTS:
            task = make_task(source_row, variant_code)

            # Skip only if the corresponding output ID is already saved
            # and contains a non-empty generated perturbation.
            if task["idx"] not in results_by_id:
                all_tasks.append(task)

    total_source_rows = len(df)
    total_expected = total_source_rows * len(VARIANTS)

    logging.info("Input rows: %s", total_source_rows)
    logging.info("Expected output rows: %s", total_expected)
    logging.info("Remaining API tasks: %s", len(all_tasks))
    logging.info("Batch size: %s", BATCH_SIZE)
    logging.info("Concurrent workers: %s", MAX_WORKERS)

    if not all_tasks:
        logging.info("All expected variants are already saved.")
    else:
        def write_checkpoint():
            ordered = [results_by_id[f"{clean_cell(r['idx'])}_{c}"]
                    for _, r in df.iterrows() for c in VARIANTS
                    if f"{clean_cell(r['idx'])}_{c}" in results_by_id]
            save_checkpoint(ordered, OUTPUT_FILE)
            return ordered

        done = 0
        failures = []
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            futures = {executor.submit(process_task, t): t for t in all_tasks}
            for future in as_completed(futures):
                task = futures[future]
                try:
                    row = future.result()
                    results_by_id[row["idx"]] = row
                    done += 1
                    logging.info("[%s/%s] saved %s", done, len(all_tasks), row["idx"])
                    if done % BATCH_SIZE == 0:
                        write_checkpoint()
                        logging.info("Checkpoint written (%s rows)", len(results_by_id))
                except Exception as exc:
                    failures.append(task["idx"])
                    log_failure(task["idx"], exc, task["unbiased_question"])
                    logging.error("[FAILED] %s: %s", task["idx"], exc)

        write_checkpoint()

    # Final output validation.
    final_rows = []
    for _, source_row in df.iterrows():
        source_idx = clean_cell(source_row["idx"])

        for variant_code in VARIANTS:
            expected_id = f"{source_idx}_{variant_code}"
            if expected_id in results_by_id:
                final_rows.append(results_by_id[expected_id])

    save_checkpoint(final_rows, OUTPUT_FILE)

    final_df = pd.DataFrame(final_rows, columns=OUTPUT_COLUMNS)

    expected_ids = {
        f"{clean_cell(row['idx'])}_{code}"
        for _, row in df.iterrows()
        for code in VARIANTS
    }
    saved_ids = set(final_df["idx"].tolist()) if not final_df.empty else set()

    missing_ids = sorted(expected_ids - saved_ids)

    logging.info("Finished.")
    logging.info("Saved rows: %s/%s", len(final_df), total_expected)
    logging.info("Output file: %s", OUTPUT_FILE)

    if missing_ids:
        logging.warning(
            "%s variants remain missing. Re-run the script to retry them.",
            len(missing_ids),
        )
        logging.warning("First missing IDs: %s", missing_ids[:20])
    else:
        logging.info("All five variants exist for every source row.")

    print("\nOutput preview:")
    print(final_df.head(10).to_string(index=False))

    return final_df


if __name__ == "__main__":
    final_df = main()

'''
To get only the usable rows from the saved file, filter in pandas:

df = pd.read_csv("non_demographic_variants.csv")
usable = df[df["non_demographic_variant"].str.strip() != df["unbiased_question"].str.strip()]
'''
