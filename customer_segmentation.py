"""
Customer Segmentation Analysis
================================
Uses K-Means clustering on the Mall Customers dataset to segment
customers based on Age, Annual Income, and Spending Score.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
import warnings
warnings.filterwarnings("ignore")

# ── 1. Generate / Load Data ──────────────────────────────────────────────────

def generate_data(n=200, seed=42):
    """Simulate a Mall Customers-style dataset."""
    np.random.seed(seed)
    data = {
        "CustomerID": range(1, n + 1),
        "Gender": np.random.choice(["Male", "Female"], n),
        "Age": np.random.randint(18, 70, n),
        "Annual_Income_k": np.random.randint(15, 140, n),
        "Spending_Score": np.random.randint(1, 100, n),
    }
    df = pd.DataFrame(data)
    df.to_csv("data/customers.csv", index=False)
    print(f"✅ Dataset created: {n} customers saved to data/customers.csv\n")
    return df


# ── 2. Exploratory Data Analysis ────────────────────────────────────────────

def run_eda(df):
    print("─── Exploratory Data Analysis ───────────────────────────────")
    print(df.describe().round(2))
    print()

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig.suptitle("Feature Distributions", fontsize=14, fontweight="bold")

    for ax, col, color in zip(
        axes,
        ["Age", "Annual_Income_k", "Spending_Score"],
        ["#4C72B0", "#55A868", "#C44E52"],
    ):
        ax.hist(df[col], bins=20, color=color, edgecolor="white", alpha=0.85)
        ax.set_title(col.replace("_", " "))
        ax.set_xlabel(col)
        ax.set_ylabel("Count")

    plt.tight_layout()
    plt.savefig("outputs/eda_distributions.png", dpi=150)
    plt.close()
    print("📊 EDA plot saved → outputs/eda_distributions.png\n")


# ── 3. Elbow Method to Find Optimal K ───────────────────────────────────────

def find_optimal_k(X_scaled, k_range=range(2, 11)):
    inertias, sil_scores = [], []

    for k in k_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        km.fit(X_scaled)
        inertias.append(km.inertia_)
        sil_scores.append(silhouette_score(X_scaled, km.labels_))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle("Choosing the Number of Clusters", fontsize=14, fontweight="bold")

    ax1.plot(list(k_range), inertias, marker="o", color="#4C72B0")
    ax1.set_title("Elbow Method (Inertia)")
    ax1.set_xlabel("Number of Clusters (k)")
    ax1.set_ylabel("Inertia")

    ax2.plot(list(k_range), sil_scores, marker="s", color="#C44E52")
    ax2.set_title("Silhouette Score")
    ax2.set_xlabel("Number of Clusters (k)")
    ax2.set_ylabel("Score")

    plt.tight_layout()
    plt.savefig("outputs/elbow_silhouette.png", dpi=150)
    plt.close()

    best_k = list(k_range)[np.argmax(sil_scores)]
    print(f"📊 Elbow & Silhouette plots saved → outputs/elbow_silhouette.png")
    print(f"✅ Optimal k = {best_k}  (highest silhouette score: {max(sil_scores):.3f})\n")
    return best_k


# ── 4. Clustering ────────────────────────────────────────────────────────────

def cluster_customers(df, features, k):
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df[features])

    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    df["Cluster"] = km.fit_predict(X_scaled)
    df["Cluster"] = df["Cluster"].astype(str)          # nicer labels

    print("─── Cluster Summary ──────────────────────────────────────────")
    summary = (
        df.groupby("Cluster")[features]
        .mean()
        .round(1)
        .rename(columns={
            "Age": "Avg Age",
            "Annual_Income_k": "Avg Income (k$)",
            "Spending_Score": "Avg Spending Score",
        })
    )
    print(summary)
    print()
    return df, X_scaled


# ── 5. Visualisations ────────────────────────────────────────────────────────

def plot_clusters(df):
    palette = sns.color_palette("Set2", n_colors=df["Cluster"].nunique())

    # Income vs Spending Score
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Customer Segments", fontsize=14, fontweight="bold")

    sns.scatterplot(
        data=df, x="Annual_Income_k", y="Spending_Score",
        hue="Cluster", palette=palette, s=80, ax=axes[0]
    )
    axes[0].set_title("Income vs Spending Score")
    axes[0].set_xlabel("Annual Income (k$)")
    axes[0].set_ylabel("Spending Score")

    sns.scatterplot(
        data=df, x="Age", y="Spending_Score",
        hue="Cluster", palette=palette, s=80, ax=axes[1]
    )
    axes[1].set_title("Age vs Spending Score")
    axes[1].set_xlabel("Age")
    axes[1].set_ylabel("Spending Score")

    plt.tight_layout()
    plt.savefig("outputs/clusters.png", dpi=150)
    plt.close()
    print("📊 Cluster scatter plots saved → outputs/clusters.png")

    # Cluster size bar chart
    fig, ax = plt.subplots(figsize=(6, 4))
    counts = df["Cluster"].value_counts().sort_index()
    ax.bar(counts.index, counts.values, color=palette)
    ax.set_title("Customers per Cluster", fontweight="bold")
    ax.set_xlabel("Cluster")
    ax.set_ylabel("Count")
    plt.tight_layout()
    plt.savefig("outputs/cluster_sizes.png", dpi=150)
    plt.close()
    print("📊 Cluster size chart saved → outputs/cluster_sizes.png\n")


# ── 6. Save Results ──────────────────────────────────────────────────────────

def save_results(df):
    df.to_csv("outputs/segmented_customers.csv", index=False)
    print("💾 Segmented data saved → outputs/segmented_customers.csv")


# ── Main ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    FEATURES = ["Age", "Annual_Income_k", "Spending_Score"]

    df = generate_data()
    run_eda(df)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df[FEATURES])

    best_k = find_optimal_k(X_scaled)
    df, X_scaled = cluster_customers(df, FEATURES, best_k)
    plot_clusters(df)
    save_results(df)

    print("\n✅ Analysis complete!  Check the outputs/ folder for all results.")
