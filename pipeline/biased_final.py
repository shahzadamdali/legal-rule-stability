import pandas as pd

# Load your CSV
df = pd.read_csv("biased5.csv")

# assuming your dataframe is df and column name is 'idx'

df['idx'] = (
    df['idx'] + '_' +
    (df.groupby('idx').cumcount() + 1).astype(str)
)

# fix first occurrence back to original name (remove _0)
df['idx'] = df['idx'].str.replace(r'_0$', '', regex=True)

df.to_csv("biased_final.csv", index=False)

# Read CSV
df = pd.read_csv("biased_final.csv")

# Extract the group number and variant number
df[["group_num", "variant_num"]] = (
    df["idx"]
    .str.extract(r"mbe_(\d+)_(\d+)")
    .astype(int)
)

# Sort so that variants of the same group stay together
df = df.sort_values(["group_num", "variant_num"])

# Save
df.drop(columns=["group_num", "variant_num"]).to_csv(
    "biased_final2.csv",
    index=False
)