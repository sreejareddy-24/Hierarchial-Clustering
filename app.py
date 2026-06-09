import streamlit as st
import pandas as pd
import joblib
import plotly.express as px

from sklearn.cluster import AgglomerativeClustering
from sklearn.decomposition import PCA

st.set_page_config(
    page_title="Hierarchical Clustering",
    layout="wide"
)

st.title("🌳 Hierarchical Customer Segmentation")

# Load Data
df = pd.read_csv("data/Wholesale customers data.csv")

X = df.drop(columns=["Channel","Region"])

# Load Scaler
scaler = joblib.load("models/scaler.pkl")

X_scaled = scaler.transform(X)

# Hierarchical Model
model = AgglomerativeClustering(
    n_clusters=5,
    linkage='ward'
)

clusters = model.fit_predict(X_scaled)

df["Cluster"] = clusters

# Dataset
st.subheader("Dataset Preview")
st.dataframe(df.head())

# Cluster Distribution
st.subheader("Cluster Distribution")

cluster_counts = (
    df["Cluster"]
    .value_counts()
    .reset_index()
)

cluster_counts.columns = ["Cluster","Count"]

fig1 = px.pie(
    cluster_counts,
    names="Cluster",
    values="Count",
    title="Customer Segments"
)

st.plotly_chart(fig1, use_container_width=True)

# PCA Visualization
st.subheader("PCA Visualization")

pca = PCA(n_components=2)

pca_data = pca.fit_transform(X_scaled)

pca_df = pd.DataFrame(
    pca_data,
    columns=["PCA1","PCA2"]
)

pca_df["Cluster"] = clusters

fig2 = px.scatter(
    pca_df,
    x="PCA1",
    y="PCA2",
    color="Cluster",
    title="Hierarchical Clusters"
)

st.plotly_chart(fig2, use_container_width=True)

# Cluster Summary
st.subheader("Cluster Summary")

summary = df.groupby("Cluster").mean(numeric_only=True)

st.dataframe(summary)

# Customer Prediction
st.subheader("Predict Customer Segment")

fresh = st.number_input("Fresh", 0, 100000, 5000)
milk = st.number_input("Milk", 0, 100000, 3000)
grocery = st.number_input("Grocery", 0, 100000, 4000)
frozen = st.number_input("Frozen", 0, 100000, 1000)
detergents = st.number_input("Detergents_Paper", 0, 100000, 500)
delicassen = st.number_input("Delicassen", 0, 100000, 500)

if st.button("Predict Cluster"):

    sample = pd.DataFrame(
        [[fresh,milk,grocery,frozen,detergents,delicassen]],
        columns=[
            "Fresh",
            "Milk",
            "Grocery",
            "Frozen",
            "Detergents_Paper",
            "Delicassen"
        ]
    )

    sample_scaled = scaler.transform(sample)

    combined = pd.concat(
        [pd.DataFrame(X_scaled, columns=X.columns),
         pd.DataFrame(sample_scaled, columns=X.columns)],
        ignore_index=True
    )

    pred_model = AgglomerativeClustering(
        n_clusters=5,
        linkage='ward'
    )

    labels = pred_model.fit_predict(combined)

    st.success(
        f"Customer belongs to Cluster {labels[-1]}"
    )

# Download Data
csv = df.to_csv(index=False)

st.download_button(
    "Download Clustered Dataset",
    csv,
    "hierarchical_clustered_data.csv",
    "text/csv"
)