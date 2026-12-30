
import json
import pandas as pd

# Load dataset
data = []

with open("retrieval_results10_gt_reference.jsonl", "r", encoding="utf-8") as f:
    for line in f:
        data.append(json.loads(line))

# Count entities per run/question
results = []

for item in data:
    question_id = item["idx"]

    for run_data in item["runs"]:
        entity_count = len(run_data.get("entities", []))

        results.append({
            "question_id": question_id,
            "run": run_data["run"],
            "entity_count": entity_count
        })

# Convert results to DataFrame
df = pd.DataFrame(results)

question_stats = df.groupby("question_id")["entity_count"].agg(
    ["mean", "min", "max", "sum"]
)

# Display results
print(df)
print(question_stats)

# Save results
df.to_csv("entity_counts_per_run.csv", index=False)
question_stats.to_csv("entity_stats_per_question.csv")
print("\nTotal questions:", df["question_id"].nunique())
print("Total runs:", len(df))
print("Total entities:", df["entity_count"].sum())
print("Average entities per run:", df["entity_count"].mean())

