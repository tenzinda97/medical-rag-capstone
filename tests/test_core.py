import pandas as pd
from src.chunking import chunk_sections
from src.retrieval import Retriever

def test_chunking_and_search():
    df = pd.DataFrame([{'label_id':'abc', 'drug_name':'Testdrug', 'section':'contraindications', 'text':'avoid aspirin allergy reactions'}])
    chunks = chunk_sections(df, 3, 1)
    assert len(chunks) == 2
    result = Retriever(chunks).search('aspirin allergy', 1)
    assert result[0]['label_id'] == 'abc'
