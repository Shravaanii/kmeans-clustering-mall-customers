# eda.py
# quick look at the customers before clustering, charts saved in images/
#
# run after prepare_data.py:  python src/eda.py

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLEAN_PATH = os.path.join(BASE, "data", "customers_clean.csv")
IMG_DIR = os.path.join(BASE, "images")

sns.set_theme(style="whitegrid")


def save(name):
    os.makedirs(IMG_DIR, exist_ok=True)
    plt.savefig(os.path.join(IMG_DIR, name), bbox_inches="tight")
    plt.close()


def distributions(df):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, col in zip(axes, ["age", "income_k", "spending_score"]):
        sns.histplot(df[col], bins=20, ax=ax)
        ax.set_title(col)
    plt.tight_layout()
    save("distributions.png")


def income_vs_spending(df):
    sns.scatterplot(data=df, x="income_k", y="spending_score", hue="gender", alpha=0.7)
    plt.xlabel("Annual income (k$)")
    plt.ylabel("Spending score (1-100)")
    plt.title("Income vs spending score (before clustering)")
    save("income_vs_spending.png")


def by_gender(df):
    print(df.groupby("gender")[["age", "income_k", "spending_score"]].mean().round(1))


def main():
    df = pd.read_csv(CLEAN_PATH)
    distributions(df)
    income_vs_spending(df)
    print("--- averages by gender ---")
    by_gender(df)
    print("\ncorrelation:")
    print(df[["age", "income_k", "spending_score"]].corr().round(2))
    print("\ncharts saved in", IMG_DIR)


if __name__ == "__main__":
    main()
