from data.preprocess import tokenize

k1 = 1.5
b = 0.75

def bm25_score_tokens(query_tokens, doc, idf_values, avgdl):
    score = 0.0
    for term in query_tokens:
        if term not in doc["freqs"]:
            continue
        f = doc["freqs"][term]
        term_idf = idf_values.get(term, 0)
        numerator = f * (k1 + 1)
        denominator = f + k1 * (1 - b + b * (doc["length"] / avgdl))
        score += term_idf * (numerator / denominator)
    return score

def rerank_by_original_query(retrieved_documents, query, docs, idf_values, avgdl):
    """Re-rank retrieved documents using only the original query."""
    query_tokens = tokenize(query)
    
    # Re-score each document
    rescored = []
    for retrieved_doc in retrieved_documents:
        # Find the original document by matching id/title
        doc_id = retrieved_doc["id"]
        doc = next((d for d in docs if d.get("source_id", d.get("id")) == doc_id), None)
        if doc is None:
            continue
        
        score = bm25_score_tokens(query_tokens, doc, idf_values, avgdl)
        rescored.append((retrieved_doc, score))
    
    # Sort by new score
    rescored.sort(key=lambda x: x[1], reverse=True)
    
    # Return just the documents in new order
    return [doc for doc, score in rescored]

def retrieve(query, augmented_queries, docs, inverted_index, idf_values, avgdl, top_k=5, progress_cb=None):
    all_queries = [query] + (augmented_queries or [])
    tokenized_queries = [tokenize(q) for q in all_queries]

    union_tokens = set()
    for tokens in tokenized_queries:
        union_tokens.update(tokens)

    candidate_docs = set()
    for token in union_tokens:
        if token in inverted_index:
            candidate_docs.update(inverted_index[token])

    candidate_docs = list(candidate_docs)

    if not candidate_docs:
        if progress_cb:
            progress_cb(100)
        return [], []

    scores = []
    total_candidate_length = len(candidate_docs)

    for i, doc_idx in enumerate(candidate_docs):
        doc = docs[doc_idx]
        aggregated_score = max(bm25_score_tokens(tokens, doc, idf_values, avgdl) for tokens in tokenized_queries)

        if aggregated_score > 0:
            scores.append((doc_idx, doc.get("source_id", doc.get("id")), doc["title"], doc["url"], aggregated_score))

        if progress_cb and ((i + 1) % 100 == 0 or (i + 1) == total_candidate_length):
            progress = int((i + 1) / total_candidate_length * 50)
            progress_cb(progress)

    scores.sort(key=lambda x: x[4], reverse=True)
    top_docs = scores[:top_k]

    retrieved_documents = []
    for doc_idx, doc_id, title, url, score in top_docs:
        doc = docs[doc_idx]
        doc_text = doc.get("text", "")
        retrieved_documents.append({
            "id": doc_id,
            "title": title,
            "url": url,
            "text": doc_text
        })

    return top_docs, retrieved_documents
