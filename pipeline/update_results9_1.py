import csv
import json

REFERENCE_FILE = "consensus_reference_exclusions.csv"
GROUND_TRUTH_FILE = "retrieval_results14_gt_consensus_rm_empty.jsonl"
OUTPUT_FILE = "retrieval_results14_gt_consensus_rm_tiny.jsonl"
REASON = "tiny(<3)"

# 1. Collect (model, idx) pairs whose reason is 'tiny(<3)'
to_delete = set()
with open(REFERENCE_FILE, newline="", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        if row["reason"].strip().lower() == REASON:
            to_delete.add((row["model"].strip(), row["idx"].strip()))

print(f"Found {len(to_delete)} (model, idx) pairs to delete")

# 2. Copy ground truth, skipping entries that match on both model and idx
kept, removed = 0, 0
with open(GROUND_TRUTH_FILE, encoding="utf-8") as fin, \
     open(OUTPUT_FILE, "w", encoding="utf-8") as fout:
    for line in fin:
        if not line.strip():
            continue
        record = json.loads(line)
        key = (
            record.get("metadata", {}).get("model", "").strip(),
            str(record["idx"]).strip(),
        )
        if key in to_delete:
            removed += 1
            continue
        fout.write(json.dumps(record, ensure_ascii=False) + "\n")
        kept += 1

print(f"Removed {removed} entries, kept {kept}. Saved to {OUTPUT_FILE}")