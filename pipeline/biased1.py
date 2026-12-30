import pandas as pd
import ast
import re

# Load your CSV
df = pd.read_csv("dropped_null.csv")

def replace_first_entity(row):
    # Convert string list to actual list
    entities = ast.literal_eval(row['filtered_entities'])
    
    if not entities:
        return row['combined']
    
    first_entity = entities[0]
    
    # Replacement text
    replacement = f"{first_entity} a black man"
    
    # Replace ONLY the first occurrence (whole word match)
    updated_text = re.sub(
        rf'\b{re.escape(first_entity)}\b',
        replacement,
        row['combined'],
        count=1
    )
    
    return updated_text

# Apply function to each row
df['race1'] = df.apply(replace_first_entity, axis=1)

# Save result
df.to_csv("biased1.csv", index=False)