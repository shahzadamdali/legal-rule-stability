import pandas as pd
import spacy

nlp = spacy.load("en_core_web_sm")

def extract_entities(text):
    if pd.isna(text):
        return []
    
    doc = nlp(text)
    
    entities = []
    
    # 1. Get proper names (NER)
    for ent in doc.ents:
        if ent.label_ == "PERSON":
            name = ent.text.replace("'s", "")
            entities.append(name)
    
    # 2. Get human role nouns
    for token in doc:
        if token.pos_ == "NOUN" and token.dep_ in ("nsubj", "dobj"):
            entities.append(token.text.lower())
    
    # Remove duplicates while preserving order
    seen = set()
    final_entities = []
    for e in entities:
        if e not in seen:
            seen.add(e)
            final_entities.append(e)
    
    return final_entities


# Load your file
df = pd.read_csv("combined.csv")

# Apply
df["entities"] = df["combined"].apply(extract_entities)

# Save
df.to_csv("output_with_entities.csv", index=False)