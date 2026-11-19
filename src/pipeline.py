import pandas as pd


def nettoyer(df: pd.DataFrame) -> pd.DataFrame:
    df = df.drop_duplicates(subset="client_id").copy()          # 1. doublons

    cols_num = [c for c in df.select_dtypes("number").columns
                if c not in ("client_id", "churn")]

    for c in cols_num:                                          # 2. négatifs -> manquants
        df[c] = df[c].where(df[c] >= 0)

    df[cols_num] = df[cols_num].fillna(df[cols_num].median())   # 3. médiane

    df = df.dropna(subset=["churn"])
    df["churn"] = df["churn"].astype(int)
    return df.reset_index(drop=True)
