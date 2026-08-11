import streamlit as st
from utils.clustering_utils import run_kmeans, run_dbscan, run_diana

def run_clustering():

    st.title("🔵 Clustering")

    if "df" not in st.session_state:
        st.warning("Fais preprocessing d'abord")
        return

    df = st.session_state["df"]

    algo = st.selectbox("Algo", ["KMeans", "DBSCAN", "DIANA"])

    if algo == "KMeans":
        k = st.slider("k", 2, 10, 3)
        labels = run_kmeans(df, k)

    elif algo == "DBSCAN":
        labels = run_dbscan(df)

    elif algo == "DIANA":
        k = st.slider("k", 2, 10, 3)
        labels = run_diana(df, k)

    st.write("Clusters:", labels)