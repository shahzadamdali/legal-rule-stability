import pandas as pd

# Load your CSV file
df = pd.read_csv("combined.csv")  # replace with your actual file name

# Extract the 'combined' column and drop any missing values
combined_text = df['combined'].dropna()

# Join all entries into one string (separated by two newlines for readability)
final_text = "\n\n".join(combined_text.astype(str))

# Write to a text file
with open("human_roles.txt", "w", encoding="utf-8") as f:
    f.write(final_text)

print("Text file created successfully!")