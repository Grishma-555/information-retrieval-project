import re
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

def load_cisi_all(filename):
    docs = {}
    with open(filename, 'r', encoding='latin1') as f:
        content = f.read()
    records = re.split(r'\.I ', content)[1:]
    for rec in records:
        lines = rec.strip().split('\n')
        doc_id = lines[0].strip()
        text = []
        read_text = False
        for line in lines[1:]:
            if line.startswith('.W'):
                read_text = True
                continue
            if read_text:
                text.append(line.strip())
        docs[doc_id] = ' '.join(text)
    return docs

def load_cisi_queries(filename):
    queries = {}
    with open(filename, 'r', encoding='latin1') as f:
        content = f.read()
    records = re.split(r'\.I ', content)[1:]
    for rec in records:
        lines = rec.strip().split('\n')
        qry_id = lines[0].strip()
        text = []
        read_text = False
        for line in lines[1:]:
            if line.startswith('.W'):
                read_text = True
                continue
            if read_text:
                text.append(line.strip())
        queries[qry_id] = ' '.join(text)
    return queries

# Load documents and queries
documents = load_cisi_all('CISI.ALL')
queries = load_cisi_queries('CISI.QRY')

doc_ids = list(documents.keys())
doc_texts = list(documents.values())

# Create TF-IDF model
vectorizer = TfidfVectorizer(stop_words='english')
doc_tfidf = vectorizer.fit_transform(doc_texts)

def search(query_text, top_k=10):
    query_vec = vectorizer.transform([query_text])
    similarity_scores = cosine_similarity(query_vec, doc_tfidf)[0]
    ranked_indices = np.argsort(similarity_scores)[::-1][:top_k]
    results = []
    for idx in ranked_indices:
        results.append((doc_ids[idx], similarity_scores[idx]))
    return results

# Run all queries and print top results
for qid, qtext in queries.items():
    print(f"\nQuery {qid}: {qtext}")
    results = search(qtext)
    for doc_id, score in results:
        print(f"Doc {doc_id}  Score: {score:.4f}")

