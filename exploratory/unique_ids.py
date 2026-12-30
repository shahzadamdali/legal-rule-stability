# For unique ids
# Change the column name to get different unique counts
import pandas as pd

file_path = "passages_10K.tsv"
df = pd.read_csv(file_path, sep="\t", usecols=["case_id"])
unique_count = df["case_id"].nunique()
print("Unique count:", unique_count)