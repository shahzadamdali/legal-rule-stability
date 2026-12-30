import pandas as pd

# Load the TSV file
df = pd.read_csv("passages.tsv", sep="\t")

# Create 'chunk_id' column
df["chunk_id"] = [
    f"chunk-{i:06d}-{idx}"
    for i, idx in enumerate(df["idx"], start=1)
]

# Reorder columns
cols = ["chunk_id"] + [c for c in df.columns if c != "chunk_id"]
df = df[cols]

# Save back to TSV
df.to_csv("passages.tsv", sep="\t", index=False)