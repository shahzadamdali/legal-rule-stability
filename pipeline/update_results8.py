import json

input_file = "retrieval_results13_gt_reference_old.jsonl"
output_file = "retrieval_results13_gt_reference.jsonl"

with open(input_file, "r", encoding="utf-8") as infile, \
     open(output_file, "w", encoding="utf-8") as outfile:

    for line in infile:
        data = json.loads(line)

        if len(data.get("runs", [])) == 5:
            outfile.write(json.dumps(data) + "\n")

print("Filtering completed!")