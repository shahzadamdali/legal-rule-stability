import pandas as pd
import ast

# Load your CSV file
df = pd.read_csv("output_with_entities.csv")

# Function to filter entities
def filter_entities(entity_str):
    try:
        # Convert string representation of list to actual list
        entity_list = ast.literal_eval(entity_str)
        
        # Keep only entities that start with a capital letter
        filtered = [e for e in entity_list if isinstance(e, str) and e[0].isupper()]
        
        return filtered
    except:
        return []

# Apply the function to create a new column
df["filtered_entities"] = df["entities"].apply(filter_entities)

# Save to a new CSV file
df.to_csv("filtered_entities.csv", index=False)

# Optional: preview result
print(df.head())