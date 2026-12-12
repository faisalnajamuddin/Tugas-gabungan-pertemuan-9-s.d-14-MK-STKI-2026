import re
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


def tokenize(teks):
    return re.findall(r"\w+", teks.lower())


dokumen = {
    "Dokumen A": "Dampak Kecerdasan Buatan pada Prestasi Akademik",
    "Dokumen B": "Pengaruh AI terhadap hasil belajar di SMK",
    "Dokumen C": "AI untuk pertanian cerdas",
}

query = "pengaruh AI terhadap hasil belajar"

kode_dok = list(dokumen.keys())
teks_dok = list(dokumen.values())

# 1. Sparse Retrieval (BM25)
corpus_token = [tokenize(teks) for teks in teks_dok]
bm25 = BM25Okapi(corpus_token, k1=1.2, b=0.75)
skor_bm25 = bm25.get_scores(tokenize(query))

# 2. Dense Retrieval (Sentence-BERT + Cosine Similarity)
# Model multilingual dipakai agar sinonim bahasa Indonesia tertangkap lebih akurat
model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
vec_dok = model.encode(teks_dok)
vec_query = model.encode([query])
skor_dense = cosine_similarity(vec_query, vec_dok)[0]

# Gabungkan hasil perbandingan
hasil = [
    (kode_dok[i], teks_dok[i], float(skor_bm25[i]), float(skor_dense[i]))
    for i in range(len(kode_dok))
]

print(f"Query: '{query}'\n")
print("Hasil BM25 (diurutkan dari skor tertinggi):")
for rank, (kode, teks, s_bm25, _) in enumerate(
    sorted(hasil, key=lambda x: x[2], reverse=True), 1
):
    print(f"  {rank}. {kode} | BM25: {s_bm25:.4f} | {teks}")

print("\nHasil Dense Retrieval (diurutkan dari Cosine Similarity tertinggi):")
for rank, (kode, teks, _, s_dense) in enumerate(
    sorted(hasil, key=lambda x: x[3], reverse=True), 1
):
    print(f"  {rank}. {kode} | Cosine: {s_dense:.4f} | {teks}")