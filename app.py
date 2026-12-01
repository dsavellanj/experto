import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.impute import SimpleImputer

st.set_page_config(page_title="Analítica Académica con IA", layout="wide")
st.title("🎓 Analítica Académica con IA")

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

st.sidebar.header("LLM - GROQ")
groq_key = st.sidebar.text_input("API Key GROQ", type="password")
client = None
model_name = None

if groq_key:
    try:
        from groq import Groq
        client = Groq(api_key=groq_key)
        models = client.models.list()
        available = sorted([m.id for m in models.data])
        if available:
            model_name = st.sidebar.selectbox("Modelo disponible", available)
    except Exception as e:
        st.sidebar.error(f"Error GROQ: {e}")

uploaded = st.file_uploader("Cargar CSV", type=["csv"])

if uploaded is not None:
    df = pd.read_csv(uploaded)
    st.subheader("Vista previa")
    st.dataframe(df.head())

    target = st.sidebar.selectbox("Variable objetivo", df.columns)

    work = df.copy()
    num_cols = work.select_dtypes(include=np.number).columns.tolist()

    if num_cols:
        work[num_cols] = SimpleImputer(strategy="median").fit_transform(work[num_cols])

        corr = work[num_cols].corr()
        st.plotly_chart(px.imshow(corr, text_auto=True, title="Correlaciones"), use_container_width=True)

        dataset_summary = work.describe(include="all").to_string()
        correlation_summary = corr.to_string()

        if client and model_name:
            if st.button("Generar hallazgos IA"):
                prompt = f"""Analiza este dataset.
Objetivo: {target}

Resumen:
{dataset_summary}

Correlaciones:
{correlation_summary}
"""

                resp = client.chat.completions.create(
                    model=model_name,
                    messages=[{"role": "user", "content": prompt}]
                )

                st.markdown(resp.choices[0].message.content)
