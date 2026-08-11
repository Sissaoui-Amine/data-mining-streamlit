import streamlit as st
from utils.classification_utils import run_classification_model

def run_classification():

    st.title("🎯 Classification")

    if "df" not in st.session_state:
        st.warning("Fais preprocessing d'abord")
        return

    df = st.session_state["df"]

    target = st.selectbox("Target", df.columns)

    model = st.selectbox("Model", ["Logistic", "Tree"])

    if st.button("Train"):
        results = run_classification_model(df, target, model)

        st.write(results)