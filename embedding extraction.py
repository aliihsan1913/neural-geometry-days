from sentence_transformers import SentenceTransformer
import numpy as np

model = SentenceTransformer('intfloat/multilingual-e5-small')

data = {
    "en": ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"],
    "tr": ["Pazartesi", "Salı", "Çarşamba", "Perşembe", "Cuma", "Cumartesi", "Pazar"],
    "de": ["Montag", "Dienstag", "Mittwoch", "Donnerstag", "Freitag", "Samstag", "Sonntag"],
    "it": ["Lunedì", "Martedì", "Mercoledì", "Giovedì", "Venerdì", "Sabato", "Domenica"]
}

embeddings = {}

for lang, words in data.items():
    print(f"{lang} dili için vektörler hesaplanıyor...")
    # E5 modeli için "query: " prefix'i anlamsal kaliteyi artırır
    prefixed = [f"query: {w}" for w in words]
    vecs = model.encode(prefixed, normalize_embeddings=True)
    embeddings[lang] = vecs
    print(f"  → shape: {vecs.shape}, norm örnek: {np.linalg.norm(vecs[0]):.4f}")

np.save("embeddings.npy", embeddings)
print("\nKaydedildi: embeddings.npy")