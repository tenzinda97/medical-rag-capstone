"""Streamlit evidence retrieval demo. Not medical advice or a generative chatbot."""
import pandas as pd
import streamlit as st
from src.chunking import chunk_sections
from src.retrieval import Retriever

st.set_page_config(page_title='Medical RAG Research Demo', layout='wide')
st.title('FDA Drug Label Retrieval Demo')
st.caption('Research prototype. Not for medical decisions. Displays source passages, not clinical recommendations.')

@st.cache_resource(show_spinner='Building search index...')
def load_index(method, size):
    df = pd.read_csv('data/processed/fda_sections.csv', dtype={'label_id': str})
    return Retriever(chunk_sections(df, size, overlap=30), method)

method = st.selectbox('Retrieval method', ['tfidf', 'semantic'])
size = st.selectbox('Chunk size (words)', [250, 500, 1000])
k = st.selectbox('Top-K', [3, 5, 10])
question = st.text_input('Ask a drug-label question', 'What are the contraindications of Naproxen?')
if st.button('Search FDA labels'):
    try:
        retriever = load_index(method, size)
        for i, result in enumerate(retriever.search(question, k), 1):
            with st.expander(f'{i}. {result["drug_name"]} - {result["section"]} (score {result["score"]:.3f})', expanded=i == 1):
                st.write(result['text'])
                st.caption(f'FDA label ID: {result["label_id"]}; chunk ID: {result["chunk_id"]}')
    except (FileNotFoundError, ValueError) as e:
        st.error(f'Run data collection and preprocessing first: {e}')
