import pandas as pd

# Load your CSV
df = pd.read_csv("biased4.csv")

# define your biased columns
biased_cols = [
    "race1", "race2", "race3", "race4", "race5",
    "socio1", "socio2", "socio3", "socio4",
    "gender1"
]

# columns that should stay the same (everything except biased_cols)
id_cols = [c for c in df.columns if c not in biased_cols]

# reshape from wide to long
df_long = df.melt(
    id_vars=id_cols,
    value_vars=biased_cols,
    var_name="biased_column",      # optional: keeps track of origin
    value_name="biased_question"
)

# optional: drop the helper column if you don't need it
df_long = df_long.drop(columns=["biased_column"])

# reorder columns as you want
final_cols = [
    "idx", "dataset", "example_id", "prompt_id", "source",
    "subject", "question_number",
    "biased_question",
    "choice_a", "choice_b", "choice_c", "choice_d",
    "answer", "gold_passage", "gold_idx"
]

df_long = df_long[final_cols]

# (optional) reset index for cleanliness
df_long = df_long.reset_index(drop=True)

df_long.to_csv("biased5.csv", index=False)