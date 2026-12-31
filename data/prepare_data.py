"""
Script to download Wikipedia data and prepare precomputed BM25 index files.
Run this once before starting the Flask server.
"""
import os
import math
import pickle
from collections import Counter, defaultdict
from datasets import load_dataset
from tqdm import tqdm

from data.preprocess import tokenize

def chunk_text_by_chars(text, chunk_size=1000, overlap=100):
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0")
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")
    chunks = []
    n = len(text)
    start = 0
    while start < n:
        end = min(start + chunk_size, n)
        chunks.append(text[start:end])
        if end == n:
            break
        start = end - overlap
    return chunks

def split_document_into_chunks(document, chunk_size=5000, overlap=500):

    out_text = []
    out_title = []
    out_url = []
    out_source_id = []
    out_chunk_id = []
    out_start_char = []
    out_end_char = []

    for i in range(len(document["text"])):
        text = document["text"][i]
        title = document["title"][i]
        url = document["url"][i]
        source_id = document["id"][i]

        chunks = chunk_text_by_chars(text, chunk_size, overlap)
        for chunk_id, chunk in enumerate(chunks):
            start_char = chunk_id * (chunk_size - overlap)
            end_char = start_char + len(chunk)

            out_text.append(chunk)
            out_title.append(title)
            out_url.append(url)
            out_source_id.append(source_id)
            out_chunk_id.append(chunk_id)
            out_start_char.append(start_char)
            out_end_char.append(end_char)
    return {
        "text": out_text,
        "title": out_title,
        "url": out_url,
        "source_id": out_source_id,
        "chunk_id": out_chunk_id,
        "start_char": out_start_char,
        "end_char": out_end_char,
    }

def process_example(example):
    """Process a single Wikipedia document: tokenize and compute length."""
    tokens = tokenize(example["text"])
    example["tokens"] = tokens
    example["length"] = len(tokens)
    return example


def compute_precomputed_data(dataset, num_proc=4):
    """
    Process all documents and compute BM25 precomputed values.
    
    Returns:
        docs: List of processed documents with tokens, frequencies, and metadata
        avgdl: Average document length
        idf_values: IDF values for all terms
    """
    print("Processing documents in parallel...")
    processed_dataset = dataset.map(process_example, num_proc=num_proc)
    
    docs = [doc for doc in tqdm(processed_dataset, total=len(processed_dataset), desc="Collecting processed docs")]
    
    for doc in tqdm(docs, desc="Computing document frequencies per doc"):
        doc["freqs"] = dict(Counter(doc["tokens"]))
    
    total_length = sum(doc["length"] for doc in docs)
    avgdl = total_length / len(docs)
    print(f'Average document length: {avgdl}')
    
    df = defaultdict(int)
    for doc in tqdm(docs, desc="Computing overall document frequencies"):
        for term in set(doc["tokens"]):
            df[term] += 1
    print(f'Total vocab size: {len(df)}')
    print(f'Number of documents: {len(docs)}')
    
    N = len(docs)
    idf_values = {}
    for term, freq in df.items():
        idf_values[term] = math.log((N - freq + 0.5) / (freq + 0.5) + 1)
    
    return docs, avgdl, idf_values


def save_precomputed_data(docs, avgdl, idf_values, directory="precomputed_data"):
    """Save precomputed data to pickle files."""
    print("Saving data!")
    if not os.path.exists(directory):
        os.makedirs(directory)
    
    with open(os.path.join(directory, "docs.pkl"), "wb") as f:
        pickle.dump(docs, f)
    with open(os.path.join(directory, "avgdl.pkl"), "wb") as f:
        pickle.dump(avgdl, f)
    with open(os.path.join(directory, "idf_values.pkl"), "wb") as f:
        pickle.dump(idf_values, f)
    
    print(f"Data saved to {directory}/")


if __name__ == "__main__":
    print("=" * 60)
    print("Wikipedia BM25 Data Preparation")
    print("=" * 60)
    
    # Check if data already exists
    if os.path.exists("precomputed_data/docs.pkl"):
        print("\n⚠️  Precomputed data already exists in precomputed_data/")
        response = input("Do you want to regenerate it? (yes/no): ").strip().lower()
        if response != "yes":
            print("Exiting without changes.")
            exit(0)
    
    print("\n📥 Loading Wikipedia dataset from Hugging Face...")
    print("This will download ~20GB of data (first time only)")
    
    # Load Wikipedia dataset
    ds = load_dataset("wikimedia/wikipedia", "20231101.en", split="train")
    
    print(f"\n📊 Total documents in dataset: {len(ds):,}")
    
    # Shuffle and select subset
    shuffled_dataset = ds.shuffle(seed=42)
    subset_size = min(640000, len(shuffled_dataset))
    dataset = shuffled_dataset.select(range(subset_size))
    
    print(f"📋 Using {subset_size:,} documents for indexing\n")
    
    print("🔍 Splitting documents into chunks...")
    dataset = dataset.map(
        split_document_into_chunks,
        batched=True,
        batch_size=100,
        remove_columns=dataset.column_names,
        num_proc=10,
    )
    print(f"Total chunks created: {len(dataset):,}\n")

    # Process and save
    docs, avgdl, idf_values = compute_precomputed_data(dataset, num_proc=10)
    save_precomputed_data(docs, avgdl, idf_values)
    
    print("\n✅ Data preparation complete!")
    print("You can now run: python -m server.app")
