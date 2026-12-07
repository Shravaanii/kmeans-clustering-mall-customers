# clustering.py
# K-Means on the mall customers
# - compares 3 feature choices (with gender, age+income+spending, income+spending)
# - picks K with the elbow method + silhouette score
# - names each cluster and saves the profiles
#
# run after prepare_data.py:  python src/clustering.py

import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLEAN_PATH = os.path.join(BASE, "data", "customers_clean.csv")
IMG_DIR = os.path.join(BASE, "images")
RESULTS_DIR = os.path.join(BASE, "results")

K_RANGE = range(2, 11)
FEATURES = ["income_k", "spending_score"]   # the final choice, see compare_feature_sets()
sns.set_theme(style="whitegrid")


def save(name):
    plt.savefig(os.path.join(IMG_DIR, name), bbox_inches="tight")
    plt.close()


def scan_k(X):
    # scale first: income (15-137) and spending score (1-99) are on different ranges
    Xs = StandardScaler().fit_transform(X)
    rows = []
    for k in K_RANGE:
        km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(Xs)
        rows.append({"k": k, "inertia": km.inertia_, "silhouette": silhouette_score(Xs, km.labels_)})
    return pd.DataFrame(rows)


def compare_feature_sets(df):
    # the old version of this project used gender as 0/1 together with the other columns.
    # after scaling, gender becomes one of the strongest "directions", so K-Means mostly
    # splits men from women. comparing silhouette scores shows the difference
    sets = {
        "age + income + spending + gender (old)": df[["age", "income_k", "spending_score"]]
            .assign(gender=(df["gender"] == "Male").astype(int)),
        "age + income + spending": df[["age", "income_k", "spending_score"]],
        "income + spending": df[FEATURES],
    }
    results = {}
    for name, X in sets.items():
        scan = scan_k(X)
        results[name] = scan
        plt.plot(scan["k"], scan["silhouette"], marker="o", label=name)
        best = scan.loc[scan["silhouette"].idxmax()]
        print(f"{name:<40} best k {int(best['k'])}, silhouette {best['silhouette']:.3f}")
    plt.xlabel("k")
    plt.ylabel("silhouette score (higher = clearer clusters)")
    plt.title("Which features give the clearest clusters?")
    plt.legend(fontsize=8)
    save("feature_sets_silhouette.png")
    return results["income + spending"]


def plot_elbow_silhouette(scan, best_k):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(scan["k"], scan["inertia"], marker="o")
    axes[0].axvline(best_k, color="red", linestyle="--", linewidth=1)
    axes[0].set_xlabel("k")
    axes[0].set_ylabel("inertia (within-cluster spread)")
    axes[0].set_title("Elbow method")
    axes[1].plot(scan["k"], scan["silhouette"], marker="o")
    axes[1].axvline(best_k, color="red", linestyle="--", linewidth=1)
    axes[1].set_xlabel("k")
    axes[1].set_ylabel("silhouette score")
    axes[1].set_title("Silhouette score")
    plt.tight_layout()
    save("elbow_and_silhouette.png")


def level(value, low, high):
    if value < low:
        return "low"
    if value > high:
        return "high"
    return "average"


def name_cluster(row):
    income = level(row["income_k"], 40, 70)
    spending = level(row["spending_score"], 40, 60)
    return f"{income} income, {spending} spending"


def plot_clusters(df, centers):
    for name, g in df.groupby("segment"):
        plt.scatter(g["income_k"], g["spending_score"], s=25, alpha=0.75, label=name)
    plt.scatter(centers["income_k"], centers["spending_score"], c="black", marker="X", s=150, label="centroid")
    plt.xlabel("Annual income (k$)")
    plt.ylabel("Spending score (1-100)")
    plt.title(f"Customer segments (k={len(centers)})")
    plt.legend(fontsize=8, loc="center left", bbox_to_anchor=(1, 0.5))
    save("clusters.png")


def plot_profiles(profile):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, col, title in zip(axes, ["customers", "age", "male_share"],
                              ["number of customers", "average age", "share of men"]):
        profile[col].plot(kind="barh", ax=ax)
        ax.set_title(title)
        ax.set_ylabel("")
    plt.tight_layout()
    save("segment_profiles.png")


def main():
    df = pd.read_csv(CLEAN_PATH)
    os.makedirs(IMG_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    print("--- comparing feature choices ---")
    scan = compare_feature_sets(df)
    scan.to_csv(os.path.join(RESULTS_DIR, "k_scan.csv"), index=False)

    best_k = int(scan.loc[scan["silhouette"].idxmax(), "k"])
    print("\n--- income + spending ---")
    print(scan.round(3).to_string(index=False))
    print("best k:", best_k)
    plot_elbow_silhouette(scan, best_k)

    scaler = StandardScaler()
    Xs = scaler.fit_transform(df[FEATURES])
    km = KMeans(n_clusters=best_k, n_init=10, random_state=42).fit(Xs)
    df["cluster"] = km.labels_

    centers = pd.DataFrame(scaler.inverse_transform(km.cluster_centers_), columns=FEATURES)
    centers["segment"] = centers.apply(name_cluster, axis=1)
    df["segment"] = df["cluster"].map(centers["segment"])

    profile = df.groupby("segment").agg(
        customers=("customer_id", "size"),
        income_k=("income_k", "mean"),
        spending_score=("spending_score", "mean"),
        age=("age", "mean"),
        male_share=("gender", lambda g: (g == "Male").mean()),
    ).round(2).sort_values("income_k")
    print("\n--- segment profiles ---")
    print(profile.to_string())

    plot_clusters(df, centers)
    plot_profiles(profile)

    df.to_csv(os.path.join(RESULTS_DIR, "cluster_assignments.csv"), index=False)
    profile.to_csv(os.path.join(RESULTS_DIR, "segment_profiles.csv"))
    with open(os.path.join(RESULTS_DIR, "summary.json"), "w") as f:
        json.dump({"features": FEATURES, "best_k": best_k,
                   "silhouette": round(float(scan["silhouette"].max()), 3),
                   "segments": profile.index.tolist()}, f, indent=2)
    print("\nsaved results/cluster_assignments.csv, segment_profiles.csv, k_scan.csv, summary.json")


if __name__ == "__main__":
    main()
