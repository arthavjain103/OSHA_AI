import pandas as pd

df = pd.read_csv("data/OSHA.csv")

df = df[
    ["summary_nr", "Abstract Text", "Degree of Injury"]
]

df = df.dropna(subset=["summary_nr", "Abstract Text"])

df = df.drop_duplicates(subset=["summary_nr"])

df.to_csv("rag/osha_rag_data.csv", index=False)

print("Data preparation completed!")
print("Shape:", df.shape)
print(df.head())