import pandas as pd

# Load the TSV file
df = pd.read_csv("passages.tsv", sep="\t")

# Drop the 'faiss_id' column
df = df.drop(columns=["faiss_id"])

# Save back to TSV
df.to_csv("passages.tsv", sep="\t", index=False)