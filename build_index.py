# build_index.py
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi
import faiss
import numpy as np
import pickle
import os

# Sample radiology corpus
CORPUS = [
    "Right lower lobe consolidation is consistent with bacterial pneumonia.",
    "Pleural effusion seen as blunting of the costophrenic angle.",
    "Cardiomegaly defined as cardiothoracic ratio greater than 0.5.",
    "Pulmonary edema presents as bilateral interstitial infiltrates.",
    "Pneumothorax appears as absence of lung markings peripherally.",
    "Atelectasis causes linear opacities typically in the lower lobes.",
    "Hilar lymphadenopathy may indicate sarcoidosis or malignancy.",
    "Ground glass opacity suggests early infection or interstitial disease.",
    "Bilateral infiltrates with fever suggest pneumonia or pulmonary edema.",
    "Widened mediastinum may indicate aortic aneurysm or lymphoma.",
]

os.makedirs("data/index", exist_ok=True)
os.makedirs("data", exist_ok=True)

# Save corpus
with open("data/index/corpus.pkl", "wb") as f:
    pickle.dump(CORPUS, f)
print("Corpus saved.")

# Build FAISS dense index
print("Building dense index...")
model = SentenceTransformer("all-MiniLM-L6-v2")
embeddings = model.encode(CORPUS, show_progress_bar=True)
embeddings = np.array(embeddings).astype("float32")
faiss.normalize_L2(embeddings)
index = faiss.IndexFlatIP(embeddings.shape[1])
index.add(embeddings)
faiss.write_index(index, "data/index/faiss.index")
print("Dense index saved.")

# Build BM25 index
print("Building BM25 index...")
bm25 = BM25Okapi([doc.split() for doc in CORPUS])
with open("data/index/bm25.pkl", "wb") as f:
    pickle.dump(bm25, f)
print("BM25 index saved.")

print("\nIndex built successfully!")