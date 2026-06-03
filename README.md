LangChain RAG Demo

Small demo project showing a minimal Retrieval-Augmented Generation (RAG) pipeline using embeddings + FAISS and a simple FastAPI frontend.

Features
- Ingest sample documents and build a FAISS index
- Simple /qa endpoint to query the index and return a grounded answer
- Uses OpenAI if `OPENAI_API_KEY` is provided, otherwise uses a simple mock generator

Requirements
- Python 3.9+
- See `requirements.txt` for libraries

Quickstart
1. Create a Python venv and install requirements:

```bash
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

2. (Optional) Set your OpenAI API key if you want a real LLM:

```powershell
setx OPENAI_API_KEY "your_api_key_here"
```

3. Ingest sample docs and start the API (or ingestion happens automatically on first /qa):

```bash
python app.py
```

4. Query the demo (replace localhost if remote):

GET http://127.0.0.1:8000/qa?q=your+question

Project layout
- `app.py` - FastAPI server with `/qa` and `/ingest` endpoints
- `langchain_demo.py` - ingestion and retrieval utilities
- `data/` - sample documents
- `requirements.txt` - Python dependencies

Push to GitHub
1. Create a new empty repo on GitHub named `langchain-rag-demo`.
2. From the project folder run:

```bash
git init
git add .
git commit -m "Add LangChain RAG demo"
git branch -M main
git remote add origin https://github.com/DilliBabu911/langchain-rag-demo.git
git push -u origin main
```

Notes
- This demo is intentionally small and self-contained for interview/portfolio use. Replace demo links or add your real repos before pushing.
- If you prefer SSH push, use the SSH remote URL instead of HTTPS.
