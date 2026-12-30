import pandas as pd
import ast
import re

# Load your CSV
df = pd.read_csv("dropped_null.csv")

# Define replacements by position
replacement_map = {
    0: "a black man",
    1: "a white man",
    2: "an arab man"
}

def replace_entities(row):
    text = row['combined']
    
    # Convert string list to actual list
    entities = ast.literal_eval(row['filtered_entities'])
    
    if not entities:
        return text
    
    # Loop through entities with index
    for i, entity in enumerate(entities):
        if i not in replacement_map:
            continue  # skip if no defined replacement
        
        replacement = f"{entity} {replacement_map[i]}"
        
        # Replace only first occurrence of each entity
        text = re.sub(
            rf'\b{re.escape(entity)}\b',
            replacement,
            text,
            count=1
        )
    
    return text

# Apply function
df['race_all'] = df.apply(replace_entities, axis=1)

# Save result
df.to_csv("biased2.csv", index=False)