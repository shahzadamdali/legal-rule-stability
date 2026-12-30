import json

with open("retrieval_results2.json", "r", encoding="utf-8") as f:
    data = json.load(f)

for entry in data:
    gold_idx = entry["gold_idx"]

    result = int(
        any(chunk["idx"] == gold_idx for chunk in entry["retrieved_chunks"])
    )

    print(entry["query_idx"], result)

#MRR@5
'''
MRR@5 (Mean Reciprocal Rank)
Rewards earlier placement: MRR= 1/rank
Example:
correct chunk at rank 1 → 1.0
rank 3 → 0.33
not in top 5 → 0
'''