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


def load_cisi_relevance(filename):
    relevance = {}
    with open(filename, 'r') as f:
        for line in f:
            parts = line.split()
            if len(parts) < 2:
                continue

            qid = parts[0]
            docid = parts[1]

            if qid not in relevance:
                relevance[qid] = set()
            relevance[qid].add(docid)

    return relevance


def precision_at_k(retrieved, relevant, k):
    retrieved_k = retrieved[:k]
    rel_count = sum(1 for d in retrieved_k if d in relevant)
    return rel_count / k


def recall_at_k(retrieved, relevant, k):
    retrieved_k = retrieved[:k]
    rel_count = sum(1 for d in retrieved_k if d in relevant)
    return rel_count / len(relevant) if relevant else 0


def average_precision(retrieved, relevant):
    score = 0.0
    hits = 0
    for i, doc in enumerate(retrieved):
        if doc in relevant:
            hits += 1
            score += hits / (i + 1)
    return score / len(relevant) if relevant else 0


def dcg_at_k(retrieved, relevant, k):
    dcg = 0.0
    for i, doc in enumerate(retrieved[:k]):
        if doc in relevant:
            dcg += 1 / np.log2(i + 2)
    return dcg


def ndcg_at_k(retrieved, relevant, k):
    ideal_dcg = dcg_at_k(list(relevant), relevant, k)
    if ideal_dcg == 0:
        return 0
    return dcg_at_k(retrieved, relevant, k) / ideal_dcg


documents = load_cisi_all('CISI.ALL')
queries = load_cisi_queries('CISI.QRY')
relevance_judgments = load_cisi_relevance('CISI.REL')

doc_ids = list(documents.keys())
doc_texts = list(documents.values())


vectorizer = TfidfVectorizer(stop_words='english')
doc_tfidf = vectorizer.fit_transform(doc_texts)

def search(query_text, top_k=10):
    query_vec = vectorizer.transform([query_text])
    scores = cosine_similarity(query_vec, doc_tfidf)[0]
    ranked_idx = np.argsort(scores)[::-1][:top_k]
    return [doc_ids[i] for i in ranked_idx]


results = {}

for qid, qtext in queries.items():
    results[qid] = search(qtext, top_k=10)



# Evaluate System

precisions = []
recalls = []
ndcgs = []
aps = []

for qid, retrieved_docs in results.items():
    relevant_docs = relevance_judgments.get(qid, set())

    precisions.append(precision_at_k(retrieved_docs, relevant_docs, 10))
    recalls.append(recall_at_k(retrieved_docs, relevant_docs, 10))
    ndcgs.append(ndcg_at_k(retrieved_docs, relevant_docs, 10))
    aps.append(average_precision(retrieved_docs, relevant_docs))

print("\n IR SYSTEM EVALUATION RESULTS ")
print(f"Precision@10 : {np.mean(precisions):.4f}")
print(f"Recall@10    : {np.mean(recalls):.4f}")
print(f"MAP          : {np.mean(aps):.4f}")
print(f"nDCG@10      : {np.mean(ndcgs):.4f}")
