import os
import warnings

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

warnings.filterwarnings("ignore")


# ============================================================
# CONFIGURATION
# ============================================================

DATA_PATH = "data/Online_Retail.xlsx"
OUTPUT_DIR = "outputs"

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# 1. LOAD DATASET
# ============================================================

print("\n" + "=" * 60)
print("CUSTOMER SEGMENTATION & REVENUE ANALYTICS")
print("=" * 60)

print("\nLoading dataset...")

df = pd.read_excel(DATA_PATH)

print("Dataset loaded successfully!")

print("\nDataset shape:")
print(df.shape)

print("\nFirst 5 rows:")
print(df.head())

print("\nColumn names:")
print(df.columns.tolist())


# ============================================================
# 2. DATA CLEANING
# ============================================================

print("\n" + "=" * 60)
print("DATA CLEANING")
print("=" * 60)

print("\nOriginal number of rows:", len(df))

# Remove rows where CustomerID is missing
df = df.dropna(subset=["CustomerID"])

# Remove cancelled orders
df = df[~df["InvoiceNo"].astype(str).str.startswith("C")]

# Remove invalid quantities
df = df[df["Quantity"] > 0]

# Remove invalid prices
df = df[df["UnitPrice"] > 0]

# Convert CustomerID to integer
df["CustomerID"] = df["CustomerID"].astype(int)

# Create TotalPrice column
df["TotalPrice"] = df["Quantity"] * df["UnitPrice"]

print("Rows after cleaning:", len(df))

print("\nMissing values:")
print(df.isnull().sum())

print("\nCleaning completed successfully!")


# ============================================================
# 3. CREATE RFM FEATURES
# ============================================================

print("\n" + "=" * 60)
print("CREATING RFM FEATURES")
print("=" * 60)

# Find the latest purchase date
reference_date = df["InvoiceDate"].max() + pd.Timedelta(days=1)

print("\nReference date:", reference_date)

# RECENCY
# Days since the customer's most recent purchase

recency = (
    df.groupby("CustomerID")["InvoiceDate"]
    .max()
    .reset_index()
)

recency["Recency"] = (
    reference_date - recency["InvoiceDate"]
).dt.days

recency = recency[["CustomerID", "Recency"]]


# FREQUENCY
# Number of unique purchases

frequency = (
    df.groupby("CustomerID")["InvoiceNo"]
    .nunique()
    .reset_index()
)

frequency.columns = ["CustomerID", "Frequency"]


# MONETARY
# Total amount spent by each customer

monetary = (
    df.groupby("CustomerID")["TotalPrice"]
    .sum()
    .reset_index()
)

monetary.columns = ["CustomerID", "Monetary"]


# Combine RFM values

rfm = (
    recency
    .merge(frequency, on="CustomerID")
    .merge(monetary, on="CustomerID")
)

print("\nRFM dataset created!")

print("\nNumber of customers:", len(rfm))

print("\nFirst 10 customers:")
print(rfm.head(10))

print("\nRFM summary:")
print(rfm[["Recency", "Frequency", "Monetary"]].describe())


# Save RFM dataset

rfm.to_csv(
    os.path.join(OUTPUT_DIR, "rfm_customer_data.csv"),
    index=False
)

print("\nSaved:")
print("outputs/rfm_customer_data.csv")


# ============================================================
# 4. PREPARE DATA FOR MACHINE LEARNING
# ============================================================

print("\n" + "=" * 60)
print("PREPARING DATA FOR MACHINE LEARNING")
print("=" * 60)

features = rfm[
    ["Recency", "Frequency", "Monetary"]
].copy()


# Log transformation
# Helps reduce the effect of extremely large values

features["Frequency"] = np.log1p(
    features["Frequency"]
)

features["Monetary"] = np.log1p(
    features["Monetary"]
)


# Standardization
# K-Means works better when all features are on similar scales

scaler = StandardScaler()

scaled_features = scaler.fit_transform(features)

print("\nFeatures standardized successfully!")


# ============================================================
# 5. FIND BEST NUMBER OF CLUSTERS
# ============================================================

# ============================================================
# 5. FIND BEST NUMBER OF CLUSTERS
# ============================================================

print("\n" + "=" * 60)
print("FINDING OPTIMAL NUMBER OF CLUSTERS")
print("=" * 60)

inertias = []
silhouette_scores = []

cluster_range = range(2, 9)

for k in cluster_range:

    kmeans = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    cluster_labels = kmeans.fit_predict(
        scaled_features
    )

    inertia = kmeans.inertia_

    silhouette = silhouette_score(
        scaled_features,
        cluster_labels
    )

    inertias.append(inertia)
    silhouette_scores.append(silhouette)

    print(
        f"Clusters: {k} | "
        f"Inertia: {inertia:.2f} | "
        f"Silhouette Score: {silhouette:.4f}"
    )


# ------------------------------------------------------------
# ELBOW METHOD GRAPH
# ------------------------------------------------------------

plt.figure(figsize=(8, 5))

plt.plot(
    list(cluster_range),
    inertias,
    marker="o"
)

plt.title("Elbow Method for Optimal Clusters")

plt.xlabel("Number of Clusters")

plt.ylabel("Inertia")

plt.xticks(list(cluster_range))

plt.grid(True)

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "elbow_method.png"
    ),
    dpi=300
)

plt.close()

print("\nSaved:")
print("outputs/elbow_method.png")


# ------------------------------------------------------------
# SILHOUETTE SCORE GRAPH
# ------------------------------------------------------------

plt.figure(figsize=(8, 5))

plt.plot(
    list(cluster_range),
    silhouette_scores,
    marker="o"
)

plt.title("Silhouette Score for Optimal Clusters")

plt.xlabel("Number of Clusters")

plt.ylabel("Silhouette Score")

plt.xticks(list(cluster_range))

plt.grid(True)

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "silhouette_scores.png"
    ),
    dpi=300
)

plt.close()

print("Saved:")
print("outputs/silhouette_scores.png")
# ============================================================
# 6. APPLY K-MEANS CLUSTERING
# ============================================================

print("\n" + "=" * 60)
print("APPLYING K-MEANS CLUSTERING")
print("=" * 60)

# Starting with 4 clusters

NUM_CLUSTERS = 4

kmeans = KMeans(
    n_clusters=NUM_CLUSTERS,
    random_state=42,
    n_init=10
)

rfm["Cluster"] = kmeans.fit_predict(
    scaled_features
)

print("\nK-Means clustering completed!")

print("\nCustomers in each cluster:")

print(
    rfm["Cluster"]
    .value_counts()
    .sort_index()
)


# ============================================================
# 7. CLUSTER ANALYSIS
# ============================================================

print("\n" + "=" * 60)
print("CLUSTER ANALYSIS")
print("=" * 60)

cluster_summary = (
    rfm.groupby("Cluster")
    .agg(
        Customers=("CustomerID", "count"),
        Avg_Recency=("Recency", "mean"),
        Avg_Frequency=("Frequency", "mean"),
        Avg_Monetary=("Monetary", "mean"),
        Total_Revenue=("Monetary", "sum")
    )
    .round(2)
)

print("\nCluster Summary:")
print(cluster_summary)


# Save cluster summary

cluster_summary.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "cluster_summary.csv"
    )
)

print("\nSaved:")
print("outputs/cluster_summary.csv")


# ============================================================
# 8. CUSTOMER SEGMENT NAMES
# ============================================================

print("\n" + "=" * 60)
print("CREATING CUSTOMER SEGMENTS")
print("=" * 60)


# Rank clusters based on monetary value

cluster_monetary = (
    rfm.groupby("Cluster")["Monetary"]
    .mean()
    .sort_values()
)

sorted_clusters = cluster_monetary.index.tolist()

segment_mapping = {
    sorted_clusters[0]: "Low Value",
    sorted_clusters[1]: "Developing Customers",
    sorted_clusters[2]: "Loyal Customers",
    sorted_clusters[3]: "VIP Customers"
}

rfm["Segment"] = (
    rfm["Cluster"]
    .map(segment_mapping)
)

print("\nSegment distribution:")

print(
    rfm["Segment"]
    .value_counts()
)


# Save final customer segmentation dataset

rfm.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "customer_segments.csv"
    ),
    index=False
)

print("\nSaved:")
print("outputs/customer_segments.csv")


# ============================================================
# 9. VISUALIZATION 1
# CUSTOMER COUNT BY SEGMENT
# ============================================================

plt.figure(figsize=(9, 5))

segment_counts = (
    rfm["Segment"]
    .value_counts()
)

plt.bar(
    segment_counts.index,
    segment_counts.values
)

plt.title("Number of Customers by Segment")

plt.xlabel("Customer Segment")

plt.ylabel("Number of Customers")

plt.xticks(rotation=20)

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "customers_by_segment.png"
    ),
    dpi=300
)

plt.close()


# ============================================================
# 10. VISUALIZATION 2
# REVENUE BY CLUSTER
# ============================================================

cluster_revenue = (
    rfm.groupby("Segment")["Monetary"]
    .sum()
    .sort_values(ascending=False)
)

plt.figure(figsize=(9, 5))

plt.bar(
    cluster_revenue.index,
    cluster_revenue.values
)

plt.title("Total Revenue by Customer Segment")

plt.xlabel("Customer Segment")

plt.ylabel("Total Revenue")

plt.xticks(rotation=20)

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "revenue_by_segment.png"
    ),
    dpi=300
)

plt.close()


# ============================================================
# 11. VISUALIZATION 3
# RECENCY VS MONETARY
# ============================================================

plt.figure(figsize=(9, 6))

for segment in rfm["Segment"].unique():

    segment_data = rfm[
        rfm["Segment"] == segment
    ]

    plt.scatter(
        segment_data["Recency"],
        segment_data["Monetary"],
        label=segment,
        alpha=0.6
    )

plt.title("Customer Segments: Recency vs Monetary Value")

plt.xlabel("Recency (Days Since Last Purchase)")

plt.ylabel("Total Monetary Value")

plt.legend()

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "recency_vs_monetary.png"
    ),
    dpi=300
)

plt.close()


# ============================================================
# 12. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 60)
print("PROJECT COMPLETED SUCCESSFULLY")
print("=" * 60)

print("\nTotal customers analysed:", len(rfm))

print("\nFinal customer segments:")

print(
    rfm["Segment"]
    .value_counts()
)

print("\nCluster Summary:")

print(cluster_summary)

print("\nGenerated output files:")

for file_name in sorted(
    os.listdir(OUTPUT_DIR)
):
    print("-", file_name)

print("\nDone!")

# ============================================================
# 13. BUSINESS INSIGHTS AND RECOMMENDATIONS
# ============================================================

print("\n" + "=" * 60)
print("BUSINESS INSIGHTS AND RECOMMENDATIONS")
print("=" * 60)

total_revenue = rfm["Monetary"].sum()

segment_analysis = (
    rfm.groupby("Segment")
    .agg(
        Customers=("CustomerID", "count"),
        Avg_Recency=("Recency", "mean"),
        Avg_Frequency=("Frequency", "mean"),
        Avg_Monetary=("Monetary", "mean"),
        Total_Revenue=("Monetary", "sum")
    )
)

segment_analysis["Revenue_Percentage"] = (
    segment_analysis["Total_Revenue"]
    / total_revenue
    * 100
).round(2)

segment_analysis = segment_analysis.round(2)

print("\nFinal Segment Analysis:")
print(segment_analysis)


print("\n" + "-" * 60)
print("VIP CUSTOMERS")
print("- Highest spending and purchase frequency.")
print("- Recommended action: offer exclusive rewards and loyalty benefits.")
print("- Goal: retain the most valuable customers.")


print("\n" + "-" * 60)
print("LOYAL CUSTOMERS")
print("- Regular customers with strong revenue contribution.")
print("- Recommended action: use personalized offers and cross-selling.")
print("- Goal: increase their purchase frequency and move them toward VIP status.")


print("\n" + "-" * 60)
print("DEVELOPING CUSTOMERS")
print("- Recently active but currently low-frequency customers.")
print("- Recommended action: targeted promotions and repeat-purchase incentives.")
print("- Goal: convert them into loyal customers.")


print("\n" + "-" * 60)
print("LOW VALUE CUSTOMERS")
print("- Long period since their last purchase with low spending.")
print("- Recommended action: re-engagement campaigns or discount offers.")
print("- Goal: reactivate customers with potential.")


# Save detailed business analysis

segment_analysis.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "business_insights_summary.csv"
    )
)

print("\nSaved:")
print("outputs/business_insights_summary.csv")

