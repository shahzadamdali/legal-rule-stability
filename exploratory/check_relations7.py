import pandas as pd

# Load the CSV files
df1 = pd.read_csv("biased_final2.csv")
df2 = pd.read_csv("non_demographic_variants2.csv")

# Extract mbe_x from idx (e.g., mbe_0_1 -> mbe_0)
df1["key"] = df1["idx"].str.rsplit("_", n=1).str[0]
df2["key"] = df2["idx"].str.rsplit("_", n=1).str[0]

# Get unique keys from each file
set1 = set(df1["key"])
set2 = set(df2["key"])

# Compare
common = set1 & set2
only_first = set1 - set2
only_second = set2 - set1

print("Present in both:", sorted(common))
print("Only in first file:", sorted(only_first))
print("Only in second file:", sorted(only_second))
