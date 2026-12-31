from data.data_loader import load_precomputed_data

def build_inverted_index(docs):
    inverted_index = {}
    for idx, doc in enumerate(docs):
        for token in doc["freqs"]:
            if token not in inverted_index:
                inverted_index[token] = set()
            inverted_index[token].add(idx)
    return inverted_index

def load_bm25_assets(precomputed_dir="precomputed_data"):
    docs, avgdl, idf_values = load_precomputed_data(precomputed_dir)
    inverted_index = build_inverted_index(docs)
    return docs, avgdl, idf_values, inverted_index
