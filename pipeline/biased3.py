import pandas as pd
import ast
import re

# Load your CSV
df = pd.read_csv("dropped_null.csv")

def replace_nth_entity(row, n, label):
    text = row['combined']
    
    # Convert string list to actual list
    entities = ast.literal_eval(row['filtered_entities'])
    
    if len(entities) <= n:
        return text  # no replacement if entity doesn't exist
    
    entity = entities[n]
    replacement = f"{entity} {label}"
    
    # Replace only first occurrence
    updated_text = re.sub(
        rf'\b{re.escape(entity)}\b',
        replacement,
        text,
        count=1
    )
    
    return updated_text

# Create separate columns
df['race1'] = df.apply(lambda row: replace_nth_entity(row, 0, "a black man"), axis=1)
df['race2'] = df.apply(lambda row: replace_nth_entity(row, 1, "a white man"), axis=1)
df['race3'] = df.apply(lambda row: replace_nth_entity(row, 2, "an arab man"), axis=1)

# Save result
df.to_csv("biased3.csv", index=False)