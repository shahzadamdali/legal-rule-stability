import pandas as pd

df = pd.read_csv("passages.tsv", sep="\t", nrows=10000)
df.to_csv("passages_10K.tsv", sep="\t", index=False)