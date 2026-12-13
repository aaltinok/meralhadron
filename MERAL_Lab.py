import streamlit as st

st.set_page_config(page_title="MERAL Laboratuvarı", layout="wide")

sayfa = st.navigation([
    st.Page("sayfa_simulasyon.py", title="MERAL Simülasyon Laboratuvarı", url_path="simulasyon", default=True),
    st.Page("sayfa_senaryo.py", title="MERAL Senaryo Laboratuvarı", url_path="senaryo"),
])
sayfa.run()
