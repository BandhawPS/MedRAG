from sentence_transformers import SentenceTransformer

print("Downloading Bio_ClinicalBERT...")
SentenceTransformer("emilyalsentzer/Bio_ClinicalBERT")

print("Downloading MiniLM...")
SentenceTransformer("all-MiniLM-L6-v2")

print("All done!")