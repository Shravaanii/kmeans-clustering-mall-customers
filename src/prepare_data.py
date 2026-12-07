# prepare_data.py
# loads the mall customers data, checks it, renames the columns to short names
# and saves data/customers_clean.csv
#
# run from the project folder:  python src/prepare_data.py

import os
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_PATH = os.path.join(BASE, "data", "mall_customers.csv")
CLEAN_PATH = os.path.join(BASE, "data", "customers_clean.csv")


def main():
    df = pd.read_csv(RAW_PATH)
    print("shape:", df.shape)
    print("columns:", list(df.columns))
    print("missing values:", df.isnull().sum().sum())
    print("duplicate rows:", df.duplicated().sum())

    df = df.rename(columns={"CustomerID": "customer_id", "Gender": "gender", "Age": "age",
                            "Annual Income (k$)": "income_k", "Spending Score (1-100)": "spending_score"})
    print("\n", df.describe().round(1))
    print("\ngender:", df["gender"].value_counts().to_dict())

    df.to_csv(CLEAN_PATH, index=False)
    print("\nsaved", CLEAN_PATH)


if __name__ == "__main__":
    main()
