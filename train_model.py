import pandas as pd
import joblib
import os

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import AgglomerativeClustering

# Load dataset
df = pd.read_csv("data/Wholesale customers data.csv")

# Features
X = df.drop(columns=["Channel", "Region"])

# Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Hierarchical Clustering
model = AgglomerativeClustering(
    n_clusters=5,
    linkage='ward'
)

clusters = model.fit_predict(X_scaled)

# Save scaler
os.makedirs("models", exist_ok=True)

joblib.dump(scaler, "models/scaler.pkl")

# Save clustered data
df["Cluster"] = clusters
df.to_csv("models/clustered_data.csv", index=False)

print("Hierarchical Clustering Completed!")