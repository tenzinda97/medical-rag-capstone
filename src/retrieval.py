"""Search chunked documents with TF-IDF or semantic embeddings."""
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

class Retriever:
    def __init__(self, chunks, method='tfidf'):
        if not chunks:
            raise ValueError('No chunks available')
        self.chunks = chunks
        self.method = method
        texts = [x['text'] for x in chunks]
        if method == 'tfidf':
            self.vectorizer = TfidfVectorizer(stop_words='english', ngram_range=(1, 2))
            self.matrix = self.vectorizer.fit_transform(texts)
        elif method == 'semantic':
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
            self.matrix = self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        else:
            raise ValueError('method must be tfidf or semantic')

    def search(self, question, k=5):
        if self.method == 'tfidf':
            q = self.vectorizer.transform([question])
            scores = cosine_similarity(q, self.matrix)[0]
        else:
            q = self.model.encode([question], normalize_embeddings=True, show_progress_bar=False)[0]
            scores = np.asarray(self.matrix) @ q
        order = np.argsort(-scores, kind='stable')[:k]
        return [{**self.chunks[i], 'score': float(scores[i])} for i in order]
