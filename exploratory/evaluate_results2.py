import json

with open("retrieval_results6.json", "r", encoding="utf-8") as f:
    data = json.load(f)

for entry in data:
    gold_idx = entry["gold_idx"]

    result = int(
        any(chunk["idx"] == gold_idx for chunk in entry["retrieved_chunks"])
    )

    print(entry["query_idx"], result)