import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

# Load the data
# Update the path to your cereal.csv file location
df = pd.read_csv('cereal.csv')

print("Dataset shape:", df.shape)
print("\nFirst few rows:")
print(df.head(10))
print("\nColumn names:")
print(df.columns.tolist())
print("\nData types:")
print(df.dtypes)

# Select the variables for clustering
variables = ['calories', 'protein', 'fat', 'sodium', 'fiber', 'carbo', 'sugars']

# Create a dataframe with just these variables
# Also keep the cereal names for reporting
df_cluster = df[['name'] + variables].copy()

# Check for missing values
print("\nMissing values:")
print(df_cluster[variables].isnull().sum())

# Remove rows with missing values in the clustering variables
df_cluster = df_cluster.dropna(subset=variables)
print(f"\nRows after removing missing values: {len(df_cluster)}")

# Standardize the features (important for k-means!)
scaler = StandardScaler()
X = df_cluster[variables].values
X_scaled = scaler.fit_transform(X)

# Perform k-means clustering with k=3
np.random.seed(42)  # For reproducibility
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
clusters = kmeans.fit_predict(X_scaled)

# Add cluster assignments to the dataframe
df_cluster['cluster'] = clusters

# Sort by cluster for easier viewing
df_cluster_sorted = df_cluster.sort_values('cluster')

# Report results
print("\n" + "="*70)
print("K-MEANS CLUSTERING RESULTS (k=3)")
print("="*70)

# Show cluster assignments for each cereal
print("\nCluster assignments by cereal:")
print("-" * 70)
for idx, row in df_cluster_sorted.iterrows():
    print(f"{row['name']:30s} -> Cluster {row['cluster']}")

print("\n" + "-" * 70)
print("Summary by cluster:")
print("-" * 70)
for cluster_id in range(3):
    cluster_cereals = df_cluster_sorted[df_cluster_sorted['cluster'] == cluster_id]
    print(f"\nCluster {cluster_id} ({len(cluster_cereals)} cereals):")
    for idx, row in cluster_cereals.iterrows():
        print(f"  {row['name']}")

# Show cluster centers (in original scale)
print("\n" + "="*70)
print("CLUSTER CENTERS (Original Scale)")
print("="*70)
cluster_centers_original = scaler.inverse_transform(kmeans.cluster_centers_)
centers_df = pd.DataFrame(cluster_centers_original, columns=variables)
centers_df.index = [f'Cluster {i}' for i in range(3)]
print(centers_df.round(2))

# Summary statistics for each cluster
print("\n" + "="*70)
print("CLUSTER CHARACTERISTICS")
print("="*70)
for cluster_id in range(3):
    cluster_data = df_cluster[df_cluster['cluster'] == cluster_id][variables]
    print(f"\nCluster {cluster_id}:")
    print(cluster_data.describe().round(2))

# Save results to CSV
output_df = df_cluster_sorted[['name', 'cluster'] + variables]
output_df.to_csv('cereal_clusters.csv', index=False)
print("\n" + "="*70)
print("Results saved to 'cereal_clusters.csv'")
print("="*70)