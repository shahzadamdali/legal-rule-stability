#Fix the json

import json
import re
from pathlib import Path


def repair_json(text: str) -> str:
    """Apply conservative repairs to common LLM JSON mistakes."""

    # Remove Markdown code fences
    text = re.sub(r"```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```", "", text)

    # Remove trailing commas before } or ]
    text = re.sub(r",\s*([}\]])", r"\1", text)

    # Fix missing commas between JSON values/objects/arrays.
    # Example: {"a": 1 "b": 2} -> {"a": 1, "b": 2}
    text = re.sub(
        r'([}\]0-9"truefalsenull])\s+(")',
        r'\1, \2',
        text,
        flags=re.IGNORECASE,
    )

    # Fix missing comma between closing object/array and next value
    # Example: [{"a": 1} {"b": 2}] -> [{"a": 1}, {"b": 2}]
    text = re.sub(r'([}\]])\s*([{\[])', r'\1, \2', text)

    return text.strip()


def load_and_repair_json(file_path: str):
    """Load JSON, repair common errors, and validate the result."""

    path = Path(file_path)
    original = path.read_text(encoding="utf-8")

    # First: try normal JSON parsing
    try:
        return json.loads(original)
    except json.JSONDecodeError:
        pass

    # Second: attempt repairs
    repaired = repair_json(original)

    try:
        data = json.loads(repaired)
    except json.JSONDecodeError as e:
        print("❌ Could not repair JSON.")
        print(f"Error: {e}")
        print(f"Line: {e.lineno}, Column: {e.colno}")
        return None

    print("✅ JSON successfully repaired.")

    # Save repaired version separately
    repaired_path = path.with_name(path.stem + "_repaired.json")
    print(f"Full path: {repaired_path.resolve()}")
    repaired_path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(f"Saved to: {repaired_path}")

    return data


# Example
data = load_and_repair_json("update_results6.txt")

if data is not None:
    print("JSON is valid and ready to use.")


import json

input_file = "update_results6.txt"
output_file = "update_results6.json"

with open(input_file, "r", encoding="utf-8") as f:
    data = json.load(f)

with open(output_file, "w", encoding="utf-8") as f:
    json.dump(data, f, indent=2, ensure_ascii=False)

print(f"Done! Saved as: {output_file}")
