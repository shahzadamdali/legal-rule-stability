import pandas as pd
import unicodedata
from difflib import SequenceMatcher

# --- Helper functions ---
def normalize_text(text):
    if pd.isna(text):
        return ""
    # Normalize unicode + lowercase + strip extra spaces
    text = unicodedata.normalize("NFKD", str(text))
    text = text.encode("ascii", "ignore").decode("ascii")
    return " ".join(text.lower().split())

def similarity(a, b):
    return SequenceMatcher(None, a, b).ratio()

# --- Load datasets ---
passages = pd.read_csv("passages.tsv", sep="\t")
qa = pd.read_csv("qa.csv")

# Ensure matching column types
passages['idx'] = passages['idx'].astype(str)
qa['gold_idx'] = qa['gold_idx'].astype(str)

# --- Merge ---
merged = pd.merge(
    qa,
    passages,
    left_on="gold_idx",
    right_on="idx",
    how="inner"
)

# --- Normalize text columns ---
merged['gold_passage_clean'] = merged['gold_passage'].apply(normalize_text)
merged['text_clean'] = merged['text'].apply(normalize_text)

# --- Compute similarity ---
merged['similarity_score'] = merged.apply(
    lambda row: similarity(row['gold_passage_clean'], row['text_clean']),
    axis=1
)

# Optional: flag matches (threshold adjustable)
#merged['is_match'] = merged['similarity_score'] > 0.9

# --- Final output ---
output = merged[[
    'gold_idx',
    'text',
    'similarity_score'
]]

# Save
output.to_excel("merged_output.xlsx", index=False)

print("Merged file saved with similarity scores!")