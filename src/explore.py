import pandas as pd

df = pd.read_csv("data/raw/clients.csv")

print("Lignes, colonnes :", df.shape)
print("\nAperçu :\n", df.head())
print("\nTypes :\n", df.dtypes)
print("\nclient_id en double :", df["client_id"].duplicated().sum())
print("\nValeurs manquantes par colonne :\n", df.isna().sum())

num = df.select_dtypes("number")
print("\nValeurs négatives par colonne numérique :\n", (num < 0).sum())

for col in df.select_dtypes(exclude="number").columns:
    print(f"\n{col} :", list(df[col].dropna().unique()[:15]))

print("\nTaux de churn :", round(df["churn"].mean() * 100, 2), "%")