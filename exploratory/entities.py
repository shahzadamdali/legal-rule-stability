import pandas as pd
import spacy

# Load spaCy English model
nlp = spacy.load("en_core_web_sm")

# Function to extract names
def extract_names(text):
    if pd.isna(text):
        return []
    
    doc = nlp(text)
    names = [ent.text for ent in doc.ents if ent.label_ == "PERSON"]
    
    # Remove duplicates while keeping order
    seen = set()
    unique_names = []
    for name in names:
        if name not in seen:
            seen.add(name)
            unique_names.append(name)
    
    return unique_names

# Load your file (change filename as needed)
df = pd.read_csv("combined.csv")  
# or: df = pd.read_excel("your_file.xlsx")

# Ensure column exists
if "combined" not in df.columns:
    raise ValueError("Column 'combined' not found in file.")

# Apply extraction
df["entities"] = df["combined"].apply(extract_names)

# Save result
df.to_csv("output_with_entities.csv", index=False)

# Preview
print(df[["combined", "entities"]].head())