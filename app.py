import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.figure_factory as ff
from sklearn.impute import SimpleImputer
from scipy.stats import zscore
import re

st.set_page_config(page_title="Analítica Académica con IA", layout="wide")

st.title("🎓 Plataforma de Analítica Académica e IA")

# GROQ
st.sidebar.header("LLM")
groq_key = st.sidebar.text_input("API Key GROQ", type="password")
model_name = st.sidebar.selectbox("Modelo", ["llama-3.3-70b-versatile","llama-3.1-8b-instant"])

uploaded = st.file_uploader("Arrastre o cargue CSV", type=['csv'])

SPANISH_NUMS = {
 'uno':1,'dos':2,'tres':3,'cuatro':4,'cinco':5,
 'uno punto cinco':1.5,'dos punto cinco':2.5,'tres punto cinco':3.5,
 'cuatro punto cinco':4.5
}

def normalize_grade(v):
    if pd.isna(v): return np.nan
    try:
        return float(v)
    except:
        s=str(v).lower().strip()
        return SPANISH_NUMS.get(s,np.nan)

if uploaded:
    df=pd.read_csv(uploaded)
    st.subheader('Vista previa')
    st.dataframe(df.head())

    st.sidebar.header('Configuración')
    target=st.sidebar.selectbox('Variable objetivo', df.columns, index=list(df.columns).index('nota_final') if 'nota_final' in df.columns else 0)
    outlier_method=st.sidebar.selectbox('Atípicos',['Winsorización','Eliminar'])
    zthr=st.sidebar.slider('Umbral Z-score',1.0,5.0,3.0,0.1)

    work=df.copy()

    for c in work.columns:
        if 'nota' in c.lower():
            work[c]=work[c].apply(normalize_grade)

    num_cols=work.select_dtypes(include=np.number).columns.tolist()

    if num_cols:
        imp=SimpleImputer(strategy='median')
        work[num_cols]=imp.fit_transform(work[num_cols])

        z=np.abs(work[num_cols].apply(zscore))
        if outlier_method=='Eliminar':
            work=work[(z<zthr).all(axis=1)]
        else:
            for c in num_cols:
                low=work[c].quantile(0.01)
                hi=work[c].quantile(0.99)
                work[c]=work[c].clip(low,hi)

    st.subheader('Calidad de datos')
    st.write({'filas':len(work),'columnas':len(work.columns)})

    if num_cols:
        st.subheader('Estadísticas descriptivas')
        st.dataframe(work[num_cols].describe())

        corr=work[num_cols].corr(numeric_only=True)
        fig=px.imshow(corr,text_auto=True,color_continuous_scale='RdBu_r',title='Correlaciones')
        st.plotly_chart(fig,use_container_width=True)

        if target in corr.columns:
            rel=corr[target].sort_values(ascending=False)
            st.subheader(f'Variables asociadas con {target}')
            st.dataframe(rel.to_frame('correlacion'))

        xvar=st.selectbox('Variable para dispersión',num_cols)
        fig2=px.scatter(work,x=xvar,y=target,color=target if target in work.columns else None,trendline='ols')
        st.plotly_chart(fig2,use_container_width=True)

        fig3=px.histogram(work,x=target)
        st.plotly_chart(fig3,use_container_width=True)

    st.subheader('Datos procesados')
    st.dataframe(work)

    if groq_key:
        try:
            from groq import Groq
            client=Groq(api_key=groq_key)

            resumen=''
            if num_cols and target in work.columns:
                resumen=str(work[num_cols].corr()[target].sort_values(ascending=False).head(10))

            if st.button('Generar hallazgos IA'):
                prompt=f'Analiza estos resultados y explica factores que afectan {target}: {resumen}'
                resp=client.chat.completions.create(
                    model=model_name,
                    messages=[{'role':'user','content':prompt}]
                )
                st.markdown(resp.choices[0].message.content)

            st.subheader('Chat con los datos')
            q=st.text_area('Pregunta al modelo')
            if st.button('Consultar IA') and q:
                contexto=work.head(50).to_csv(index=False)
                resp=client.chat.completions.create(
                    model=model_name,
                    messages=[{'role':'system','content':'Eres científico de datos educativo.'},
                              {'role':'user','content':f'Datos:\n{contexto}\nPregunta:{q}'}]
                )
                st.write(resp.choices[0].message.content)
        except Exception as e:
            st.warning(f'Error LLM: {e}')
