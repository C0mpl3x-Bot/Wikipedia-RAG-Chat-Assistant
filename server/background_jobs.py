import threading
from rag.pipeline import run_pipeline

search_jobs = {}

def start_search_job(query, docs, inverted_index, idf_values, avgdl):
    search_jobs[query] = {"progress": 0, "answer": None}

    def progress_cb(p):
        search_jobs[query]["progress"] = int(p)

    def worker():
        result = run_pipeline(
            query=query,
            docs=docs,
            inverted_index=inverted_index,
            idf_values=idf_values,
            avgdl=avgdl,
            progress_cb=progress_cb
        )
        search_jobs[query]["answer"] = result["answer"]
        search_jobs[query]["retrieved_docs"] = result["retrieved_docs"]
        search_jobs[query]["augmented"] = result["augmented_queries"]
        search_jobs[query]["progress"] = 100

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
