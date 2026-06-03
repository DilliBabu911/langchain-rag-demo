"""FastAPI app exposing simple /qa endpoint for the demo.

Start with: `python app.py` (uses uvicorn)
"""
from fastapi import FastAPI, Query
import uvicorn
from threading import Thread
import os

from langchain_demo import build_index, answer_query

app = FastAPI()
INDEX_PATH = 'faiss_index'
DATA_DIR = 'data'

# Ensure index exists at startup (non-blocking)
def ensure_index():
    if not os.path.exists(INDEX_PATH):
        try:
            build_index(DATA_DIR, INDEX_PATH)
        except Exception as e:
            print('Index build failed or skipped:', e)

@app.on_event('startup')
def startup_event():
    # build index in a background thread to avoid blocking startup
    t = Thread(target=ensure_index)
    t.start()

@app.get('/qa')
def qa(q: str = Query(..., description='Question to ask')):
    res = answer_query(q, INDEX_PATH)
    return {'query': q, 'answer': res}

if __name__ == '__main__':
    uvicorn.run('app:app', host='127.0.0.1', port=8000, reload=False)
