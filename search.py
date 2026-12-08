from sentence_transformers import SentenceTransformer
import numpy as np

model = SentenceTransformer("all-MiniLM-L6-v2")

sentences = [
    "How do I reset my password?",
    "The cat sat on the windowsill.",
    "Best pizza places in Brooklyn",
    "I forgot my login details",
    "Where can I get good Neapolitan pizza?",
    "A kitten is lying by the window",
    "Our quarterly revenue grew by 12%",
    "Sales went up this quarter",
    "How do neurons communicate?",
    "Synapses pass signals between brain cells",
]

vectors = model.encode(sentences)
print("Shape:", vectors.shape)

query = "I can't log into my account"
q = model.encode([query])[0]

def cosine(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

scores = [cosine(q, v) for v in vectors]

for i in np.argsort(scores)[::-1][:3]:
    print(round(float(scores[i]), 3), sentences[i])