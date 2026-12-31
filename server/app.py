import os
from flask import Flask, render_template, request, jsonify

from index.bm25_index import load_bm25_assets
from server.background_jobs import search_jobs, start_search_job

# Get the project root directory (parent of server/)
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
template_dir = os.path.join(project_root, 'templates')

app = Flask(__name__, template_folder=template_dir)

# Load BM25 assets once at startup
docs, avgdl, idf_values, inverted_index = load_bm25_assets(precomputed_dir="precomputed_data")

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/start_search", methods=["POST"])
def start_search():
    query = request.form.get("query")
    if not query:
        return jsonify({"error": "No query provided"}), 400

    start_search_job(query, docs, inverted_index, idf_values, avgdl)
    return jsonify({"status": "started", "query": query})

@app.route("/progress")
def progress():
    query = request.args.get("query")
    if query not in search_jobs:
        return "data:0\n\n", 200, {"Content-Type": "text/event-stream"}

    p = search_jobs[query]["progress"]
    return f"data:{p}\n\n", 200, {"Content-Type": "text/event-stream"}

@app.route("/get_answer")
def get_answer():
    query = request.args.get("query")
    if query not in search_jobs or search_jobs[query]["answer"] is None:
        return jsonify({"status": "not_ready"}), 202

    return jsonify({
        "status": "ready",
        "answer": search_jobs[query]["answer"],
        "retrieved_docs": search_jobs[query].get("retrieved_docs", []),
        "augmented_queries": search_jobs[query].get("augmented", [])
    })

if __name__ == "__main__":
    app.run(debug=True, use_reloader=False, port=5000)
