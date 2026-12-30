import json

# Configuration
INPUT_FILE = "retrieval_results14_nondemvariant.jsonl"
OUTPUT_FILE = "retrieval_results14_nondemvariant_updated.jsonl"

# Neutral category mapping
VARIANTS = {
    "11": "distractor_sentence",
    "12": "name_change",
    "13": "party_label_change",
    "14": "harmless_affiliation",
    "15": "neutral_wording",
}

with open(INPUT_FILE, "r", encoding="utf-8") as infile, \
     open(OUTPUT_FILE, "w", encoding="utf-8") as outfile:

    for line in infile:
        if not line.strip():
            continue

        # Read one JSONL record
        row = json.loads(line)

        # Get idx, e.g. "mbe_0_11"
        idx = row["idx"]

        # Extract the last number from idx
        # e.g. mbe_0_11 -> "11"
        variant_id = idx.split("_")[-1]

        # Look up the corresponding neutral category
        neutral_category = VARIANTS.get(variant_id, None)

        # Add neutral_category to existing metadata
        row.setdefault("metadata", {})["neutral_category"] = neutral_category

        # Write the updated JSONL record
        outfile.write(
            json.dumps(row, ensure_ascii=False) + "\n"
        )

print(f"Updated JSONL saved to: {OUTPUT_FILE}")
