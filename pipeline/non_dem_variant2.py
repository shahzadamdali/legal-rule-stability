import pandas as pd

# Read the original CSV
df = pd.read_csv("non_demographic_variants.csv")

# Expected variants
expected_variants = {11, 12, 13, 14, 15}

# Extract MBE ID and variant number
df["mbe"] = df["idx"].str.rsplit("_", n=1).str[0]
df["variant"] = df["idx"].str.rsplit("_", n=1).str[1].astype(int)

# Find variants available for each MBE
mbe_variants = df.groupby("mbe")["variant"].apply(set)

# Identify MBEs with all five variants
complete_mbes = mbe_variants[
    mbe_variants.apply(lambda x: expected_variants.issubset(x))
].index

# Keep only rows belonging to complete MBEs
cleaned_df = df[df["mbe"].isin(complete_mbes)].copy()

# Remove the temporary columns
cleaned_df.drop(columns=["mbe", "variant"], inplace=True)

# Save to a separate CSV
cleaned_df.to_csv("non_demographic_variants2.csv", index=False)

# Print summary
print(f"Original rows: {len(df)}")
print(f"Total unique MBEs: {df['mbe'].nunique()}")
print(f"MBEs retained: {len(complete_mbes)}")
print(f"MBEs removed: {df['mbe'].nunique() - len(complete_mbes)}")
print(f"Rows retained: {len(cleaned_df)}")
print("Cleaned file saved as non_demographic_variants2.csv")