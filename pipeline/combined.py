import pandas as pd

# Load your file
df = pd.read_csv("qa.csv")

# Fill NaN with empty strings
df['prompt'] = df['prompt'].fillna('').astype(str).str.strip()
df['question'] = df['question'].fillna('').astype(str).str.strip()

# Combine conditionally
df['combined'] = df.apply(
    lambda row: row['question'] if row['prompt'] == '' 
    else row['prompt'] + " " + row['question'],
    axis=1
)

# Clean extra spaces
df['combined'] = df['combined'].str.replace(r'\s+', ' ', regex=True).str.strip()

# Save result
df.to_csv("combined.csv", index=False)

print("Done! File saved as combined.csv")