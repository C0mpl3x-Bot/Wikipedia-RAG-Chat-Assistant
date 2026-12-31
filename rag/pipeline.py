from rag.generator import generate_augmented_queries, generate_answer
from retrieval.bm25_retriever import retrieve, rerank_by_original_query

def run_pipeline(query, docs, inverted_index, idf_values, avgdl, progress_cb=None):
    augmented_queries = generate_augmented_queries(query)

    if progress_cb:
        progress_cb(0)

    # Stage 1: Retrieve top 20 using all queries (broad recall)
    _, retrieved_documents = retrieve(
        query=query,
        augmented_queries=augmented_queries,
        docs=docs,
        inverted_index=inverted_index,
        idf_values=idf_values,
        avgdl=avgdl,
        top_k=50,
        progress_cb=progress_cb
    )

    # Stage 2: Re-rank using only original query and take top 5
    if retrieved_documents:
        retrieved_documents = rerank_by_original_query(
            retrieved_documents, query, docs, idf_values, avgdl
        )[:10]

    if not retrieved_documents:
        if progress_cb:
            progress_cb(100)
        return {
            "answer": "No relevant documents found to answer your query.",
            "retrieved_docs": [],
            "augmented_queries": augmented_queries
        }

    if progress_cb:
        progress_cb(60)

    if progress_cb:
        progress_cb(80)

    answer = generate_answer(query, retrieved_documents)

    if progress_cb:
        progress_cb(100)

    return {
        "answer": answer,
        "retrieved_docs": retrieved_documents,
        "augmented_queries": augmented_queries
    }
