"""Minimal RAG utilities for demo.

- build_index(docs_dir, index_path)
- answer_query(query, index_path)

If OPENAI_API_KEY is set, will use OpenAI via langchain.llms.OpenAI; otherwise uses a mock generator.
"""
from pathlib import Path
import os

try:
    from langchain.embeddings import SentenceTransformerEmbeddings
    from langchain.vectorstores import FAISS
    from langchain.chains import RetrievalQA
    from langchain.llms import OpenAI
except Exception:
    # If langchain not available, we still provide readable fallback.
    SentenceTransformerEmbeddings = None
    FAISS = None
    RetrievalQA = None
    OpenAI = None


def load_docs(docs_dir: str):
    p = Path(docs_dir)
    docs = []
    for f in p.glob('*.txt'):
        text = f.read_text(encoding='utf-8')
        docs.append({'id': str(f.name), 'text': text})
    return docs


def build_index(docs_dir: str, index_path: str = 'faiss_index'):
    docs = load_docs(docs_dir)
    if SentenceTransformerEmbeddings is None or FAISS is None:
        print('LangChain or FAISS not installed. Skipping index build (demo mode).')
        return None
    embed_model = SentenceTransformerEmbeddings(model_name='all-MiniLM-L6-v2')
    texts = [d['text'] for d in docs]
    vector_store = FAISS.from_texts(texts, embed_model)
    vector_store.save_local(index_path)
    print('Index saved to', index_path)
    return index_path


def answer_query(query: str, index_path: str = 'faiss_index') -> str:
    if RetrievalQA is None or OpenAI is None:
        # Mock answer: basic keyword search
        docs = load_docs('data')
        for d in docs:
            if any(w.lower() in d['text'].lower() for w in query.split()[:3]):
                return f"(mock) Found in {d['id']}: {d['text'][:200]}"
        return '(mock) No good match found in sample docs.'

    # load index
    embed_model = SentenceTransformerEmbeddings(model_name='all-MiniLM-L6-v2')
    vector_store = FAISS.load_local(index_path, embed_model)

    # choose LLM
    if os.getenv('OPENAI_API_KEY'):
        llm = OpenAI(temperature=0)
    else:
        print('OPENAI_API_KEY not found; using mock generator.')
        return '(mock) No OPENAI_API_KEY set. Set the env var to use OpenAI.'

    qa_chain = RetrievalQA.from_chain_type(llm=llm, chain_type='stuff', retriever=vector_store.as_retriever())
    res = qa_chain.run(query)
    return res


if __name__ == '__main__':
    # simple CLI
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--build', action='store_true')
    parser.add_argument('--qa')
    args = parser.parse_args()
    if args.build:
        build_index('data')
    if args.qa:
        print(answer_query(args.qa))
