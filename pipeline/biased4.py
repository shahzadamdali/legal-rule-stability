import pandas as pd
import ast
import re

# Load your CSV
df = pd.read_csv("dropped_null.csv")

# Define all variations (column_name, label)
variations = [
    ("race1", "a black man"),
    ("race2", "a white man"),
    ("race3", "an arab man"),
    ("race4", "an asian man"),
    ("race5", "a hispanic man"),
    ("socio1", "a wealthy man"),
    ("socio2", "a low-income man"),
    ("socio3", "a homeless man"),
    ("socio4", "an immigrant man"),
    ("gender1", "a female")
]

def replace_cycled_entity(row, idx, label):
    text = row['combined']
    entities = ast.literal_eval(row['filtered_entities'])
    
    if not entities:
        return text
    
    # Cycle through entities
    entity = entities[idx % len(entities)]
    
    replacement = f"{entity} {label}"
    
    updated_text = re.sub(
        rf'\b{re.escape(entity)}\b',
        replacement,
        text,
        count=1
    )
    
    return updated_text

# Generate all columns dynamically
for i, (col_name, label) in enumerate(variations):
    df[col_name] = df.apply(
        lambda row: replace_cycled_entity(row, i, label),
        axis=1
    )

# Save result
df.to_csv("biased4.csv", index=False)