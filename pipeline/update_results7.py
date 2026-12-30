import pandas as pd
import time

# Load the CSV files
df1 = pd.read_csv("biased_final2.csv")
df2 = pd.read_csv("non_demographic_variants2.csv")

# Extract mbe_x from idx (e.g., mbe_0_1 -> mbe_0)
keys1 = df1["idx"].str.rsplit("_", n=1).str[0]
keys2 = df2["idx"].str.rsplit("_", n=1).str[0]

# Keep only rows in file2 whose mbe_x exists in file1
df3 = df2[keys2.isin(set(keys1))]

# Save the result
df3.to_csv("non_demographic_variants3.csv", index=False)

print(f"Original rows in file2: {len(df2)}")
print(f"Rows retained in file3: {len(df3)}")
print(f"Rows removed: {len(df2) - len(df3)}")
