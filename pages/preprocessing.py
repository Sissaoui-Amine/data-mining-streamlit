import streamlit as st
import pandas as pd
import numpy as np
from utils.preprocessing_utils import handle_missing, normalize_data

def run_preprocessing():

    st.title("⚙️ Préprocessing")

    uploaded_file = st.file_uploader("Charger CSV", type=["csv"])

    if uploaded_file:
        df = pd.read_csv(uploaded_file)
        st.session_state["df"] = df

    if "df" not in st.session_state:
        st.warning("Upload un fichier")
        return

    df = st.session_state["df"]

    st.dataframe(df.head())

    # Missing values
    if st.button("Remplacer valeurs manquantes"):
        df = handle_missing(df)
        st.session_state["df"] = df

    # Normalisation
    method = st.selectbox("Scaler", ["MinMax", "Standard"])
    if st.button("Appliquer normalisation"):
        df = normalize_data(df, method)
        st.session_state["df"] = df

    st.dataframe(df.head())