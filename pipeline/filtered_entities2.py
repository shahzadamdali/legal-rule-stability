import pandas as pd
import ast

df = pd.read_csv("filtered_entities.csv")

# Convert string representation of lists into actual lists
df['filtered_entities'] = df['filtered_entities'].apply(ast.literal_eval)

# Keep only rows where the list is not empty
df = df[df['filtered_entities'].apply(len) > 0]

df.to_csv("dropped_null.csv", index=False)

print(df)