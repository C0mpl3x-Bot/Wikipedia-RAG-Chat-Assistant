# Wiki-RAG

I built Wiki-RAG after university as a side project. It is a question-answering system that uses retrieval-augmented generation (RAG) over English Wikipedia. A fixed-seed data pipeline samples up to 640,000 articles, splits them into overlapping passages, and precomputes BM25 statistics for reuse across runs.

For each question, the Qwen2.5-3B-Instruct large language model (LLM) is prompted to generate five alternative phrasings to help surface passages that use different wording. An inverted index narrows the search. BM25 scores matching passages using term frequency (TF), inverse document frequency (IDF), and passage-length normalization, then keeps up to 50 candidates. The system then reranks those candidates against the original question using the first indexed passage from each candidate’s source article and passes up to 10 passages to Qwen as answer context. The Flask interface shows search progress and returns the answer alongside links to the retrieved Wikipedia articles.

See [How the RAG Pipeline Works](#how-the-rag-pipeline-works) for the implementation and [Setup](#setup) for instructions to run Wiki-RAG with the bundled index.

## Demo

![Wiki-RAG answering “What is dark matter?” and listing the retrieved Wikipedia sources](docs/wiki-rag-demo.png)

## Features

| Component | Implementation |
| --- | --- |
| Corpus | Up to 640,000 articles sampled from the November 2023 English Wikipedia snapshot |
| Retrieval | Inverted index and BM25 with configurable `k1` and `b` |
| Query expansion | Qwen2.5-3B-Instruct is prompted for five alternative phrasings |
| Answer generation | Qwen receives up to 10 reranked passages as context |
| Web interface | Flask chat with background processing, progress updates, and Wikipedia source links |

## Project Structure

```text
Wiki-Rag/
├── README.md
├── .gitignore
├── .gitattributes
├── data/                 # Data preparation and loading
│   ├── data_loader.py
│   ├── prepare_data.py
│   └── preprocess.py
├── docs/                 # Demo screenshot
│   └── wiki-rag-demo.png
├── index/                # Load BM25 data and build the inverted index
│   ├── bm25_index.py
│   └── build_index.py
├── retrieval/            # Score, retrieve, and rerank Wikipedia passages
│   └── bm25_retriever.py
├── rag/                  # Expand queries, build prompts, and generate answers
│   ├── generator.py
│   ├── pipeline.py
│   └── prompting.py
├── server/               # Flask routes and background search jobs
│   ├── app.py
│   └── background_jobs.py
├── templates/            # Web interface
│   └── index.html
├── precomputed_data/     # BM25 archive and locally extracted index
│   └── wiki-rag-bm25.tar.gz
└── requirements.txt     # Python dependencies
```

## Setup

Run these commands from the project root.

### 1. Install dependencies

On macOS or Linux, create and activate a Python virtual environment.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows PowerShell, use the following commands.

~~~powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
~~~

### 2. Prepare Wikipedia data

The precomputed index is packaged as `precomputed_data/wiki-rag-bm25.tar.gz` and stored with Git LFS. Downloading this 1.49 GB archive lets you skip the full Wikipedia download and preprocessing. If your clone already has the full archive, you can go straight to extraction.

From the project root, run these commands. Install Git LFS first if `git lfs version` is unavailable.

~~~sh
git lfs install --local
git lfs pull --include="precomputed_data/wiki-rag-bm25.tar.gz"
tar -xzf precomputed_data/wiki-rag-bm25.tar.gz precomputed_data/docs.pkl precomputed_data/avgdl.pkl precomputed_data/idf_values.pkl
~~~

The extraction command puts the three index files in `precomputed_data/` at the project root. The extracted files take roughly 3.65 GB of disk space in addition to the archive.

| File | Contents |
| --- | --- |
| `docs.pkl` | Passage text, article metadata, tokens, and term counts |
| `avgdl.pkl` | Average token count per passage |
| `idf_values.pkl` | Corpus-wide inverse document frequency values |

To rebuild the index, run `python -m data.prepare_data` from the project root. It downloads the `20231101.en` snapshot, shuffles with a fixed seed, samples up to 640,000 articles, and splits them into overlapping passages before computing the BM25 statistics. The English Wikipedia text comes from Wikipedia contributors and is shared under the [CC BY-SA 3.0 licence](https://creativecommons.org/licenses/by-sa/3.0/) and, where applicable, the GNU Free Documentation License. The precomputed data retains article titles and source URLs alongside the passage text and token statistics. See the [Wikipedia dataset card](https://huggingface.co/datasets/wikimedia/wikipedia) for licensing details.

The app loads these files and builds the inverted index at startup. The original dataset can also remain in the Hugging Face cache, so disk usage can include both the download and the processed data.

### 3. Start the app

```sh
python -m server.app
```

Open [http://localhost:5000](http://localhost:5000) and enter a question. On the first launch, the app downloads Qwen2.5-3B-Instruct and the required NLTK resources if they are missing from the local cache. The model runs on CPU in 32-bit precision, so its weights alone use roughly 12.4 GB of RAM. The passage data and inverted index also stay in memory. The browser loads jQuery and Bootstrap from CDNs.

## How the RAG Pipeline Works

1. Query expansion. Qwen is prompted to generate five alternative phrasings. The retriever searches with those phrasings and the original question.
2. Tokenization and retrieval. The retriever tokenizes the original question and its rewrites, then uses the union of their tokens to gather candidates from the inverted index. It assigns each passage its highest BM25 score across the queries.
3. Reranking. The pipeline takes up to 50 candidates and scores the first indexed passage from each candidate’s source article using the original question. It uses those scores to reorder the candidates and keeps up to 10 passages for answer generation.
4. Answer generation. The app includes those passages in Qwen's prompt and asks it to answer using the supplied context. If the passages are insufficient, the prompt asks the model to say so. The web app displays the answer and, when applicable, links to the retrieved Wikipedia articles.

## Flask Routes

| Method | Route | Purpose |
| --- | --- | --- |
| GET | `/` | Render the chatbot interface |
| POST | `/start_search` | Start retrieval and generation in a background thread |
| GET | `/progress` | Send the current progress as a server-sent event |
| GET | `/get_answer` | Return the answer, retrieved passages, and query rewrites as JSON when ready |

[Flask route definitions](server/app.py)

## Configuration

| Setting | File |
| --- | --- |
| Wikipedia sample size and data preparation workers | [data/prepare_data.py](data/prepare_data.py) |
| BM25 parameters (`k1=1.5`, `b=0.75`) | [retrieval/bm25_retriever.py](retrieval/bm25_retriever.py) |
| Candidate count and reranking cutoff | [rag/pipeline.py](rag/pipeline.py) |
| Qwen model and query expansion count | [rag/generator.py](rag/generator.py) |
| Flask port | [server/app.py](server/app.py) |

## Troubleshooting

- Missing `docs.pkl`. Extract the precomputed archive from the project root using the setup command above.
- Python cannot find the `data` module. Start Flask from the project root with `python -m server.app`.
- Data preparation runs out of memory. Reduce `subset_size` or lower the `num_proc` worker counts in [data/prepare_data.py](data/prepare_data.py).
- Code changes do not appear after saving. Flask's reloader is disabled to avoid loading the model twice. Restart the server after edits.

## Publishing the archive

Enable Git LFS in your local repository with `git lfs install --local` before staging `precomputed_data/wiki-rag-bm25.tar.gz`. The tracked path is set in [.gitattributes](.gitattributes). Git keeps the extracted files in `precomputed_data/` out of the commit.
