# agents/retrieval.py
from sentence_transformers import SentenceTransformer
from models.state import AgentState
import faiss
import numpy as np
import pickle
import os

# Determine index path relative to project root
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INDEX_DIR = os.path.join(BASE_DIR, "data", "index")

_retrieval_agent = None


class RetrievalAgent:
    def __init__(self, corpus, bm25, faiss_index):
        self.model = SentenceTransformer("all-MiniLM-L6-v2")
        self.bm25 = bm25
        self.faiss_index = faiss_index
        self.corpus = corpus

    def retrieve(self, query: str, k: int = 5) -> list:
        # Dense retrieval
        q_emb = self.model.encode([query])
        q_emb = np.array(q_emb).astype("float32")
        faiss.normalize_L2(q_emb)
        _, dense_ids = self.faiss_index.search(q_emb, k)

        # Lexical retrieval (BM25)
        bm25_scores = self.bm25.get_scores(query.split())
        bm25_ids = np.argsort(bm25_scores)[::-1][:k]

        # Reciprocal Rank Fusion
        scores = {}
        for rank, idx in enumerate(dense_ids[0]):
            scores[int(idx)] = scores.get(int(idx), 0) + 1 / (rank + 60)
        for rank, idx in enumerate(bm25_ids):
            scores[int(idx)] = scores.get(int(idx), 0) + 1 / (rank + 60)

        ranked = sorted(scores, key=scores.get, reverse=True)[:k]
        return [{"text": self.corpus[i], "score": round(scores[i], 4)} for i in ranked]


def get_retrieval_agent():
    global _retrieval_agent
    if _retrieval_agent is None:
        corpus_path = os.path.join(INDEX_DIR, "corpus.pkl")
        bm25_path = os.path.join(INDEX_DIR, "bm25.pkl")
        faiss_path = os.path.join(INDEX_DIR, "faiss.index")

        with open(corpus_path, "rb") as f:
            corpus = pickle.load(f)
        with open(bm25_path, "rb") as f:
            bm25 = pickle.load(f)
        faiss_index = faiss.read_index(faiss_path)
        _retrieval_agent = RetrievalAgent(corpus=corpus, bm25=bm25, faiss_index=faiss_index)
    return _retrieval_agent


def retrieval_node(state: AgentState) -> AgentState:
    agent = get_retrieval_agent()
    state["retrieved_docs"] = agent.retrieve(state["query"])
    return state