import re
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer
from sklearn.metrics import ndcg_score
from sklearn.metrics.pairwise import cosine_similarity

dokumen = {
    "D1": (
        "Analisis pengaruh AI terhadap hasil belajar mahasiswa pemrograman di fakultas teknik "
        "melalui studi survei kelas semester genap"
    ),
    "D2": "Dampak kecerdasan buatan pada prestasi akademik mahasiswa perguruan tinggi",
    "D3": "Penerapan asisten virtual AI untuk mendorong capaian belajar siswa sekolah menengah",
    "D4": "Efektivitas pembelajaran berbasis artificial intelligence pada mutu pendidikan vokasi",
    "D5": "Peran teknologi machine learning generatif dalam peningkatan performa studi mahasiswa",
    "D6": "Pengaruh motivasi belajar terhadap hasil belajar siswa sekolah dasar",
    "D7": "Pengaruh metode diskusi kelompok terhadap hasil belajar sejarah di sekolah menengah pertama",
    "D8": "Pengaruh lingkungan kelas terhadap hasil belajar peserta didik pada mata pelajaran ipa",
    "D9": "Penerapan AI untuk sistem irigasi otomatis pada lahan pertanian cerdas",
    "D10": "Klasifikasi penyakit daun tanaman memanfaatkan kecerdasan buatan dan citra digital",
    "D11": "Evaluasi kelaikan instalasi listrik rumah panggung menurut standar PUIL",
    "D12": "Analisis keanekaragaman burung pada ruang terbuka hijau kawasan kampus",
    "D13": "Pengembangan sistem informasi administrasi kepegawaian berbasis web di sekolah",
    "D14": "Modifikasi alat penyiram elektrik berbasis mikrokontroler untuk lahan pertanian",
    "D15": "Pembudayaan literasi membaca dan meringkas teks pada siswa sekolah dasar",
}

# Label relevansi manusia untuk 5 dokumen relevan (3: sangat relevan, 2: relevan, 1: cukup relevan)
label_relevansi = {"D1": 3, "D2": 3, "D3": 2, "D4": 2, "D5": 1}
query = "pengaruh AI terhadap hasil belajar"

doc_ids = list(dokumen.keys())
teks_dok = list(dokumen.values())
y_true = np.array([[label_relevansi.get(d, 0) for d in doc_ids]], dtype=float)


def tokenize(teks):
    return re.findall(r"\w+", teks.lower())


def rrf_fusion(rank_bm25, rank_dense, k=60):
    skor = {d: 0.0 for d in doc_ids}
    for daftar in (rank_bm25, rank_dense):
        for posisi, doc_id in enumerate(daftar, 1):
            skor[doc_id] += 1.0 / (k + posisi)
    urutan = sorted(skor, key=skor.get, reverse=True)
    return urutan, skor


def evaluasi(ranking, skor_per_doc, k_recall=5):
    total_relevan = sum(1 for v in label_relevansi.values() if v > 0)
    recall5 = sum(1 for d in ranking[:k_recall] if label_relevansi.get(d, 0) > 0) / total_relevan
    mrr = next((1.0 / pos for pos, d in enumerate(ranking, 1) if label_relevansi.get(d, 0) > 0), 0.0)

    y_score = np.array([[skor_per_doc[d] for d in doc_ids]], dtype=float)
    ndcg5 = float(ndcg_score(y_true, y_score, k=5))
    ndcg10 = float(ndcg_score(y_true, y_score, k=10))
    return recall5, mrr, ndcg5, ndcg10


# 1. BM25 (rank_bm25)
corpus_token = [tokenize(t) for t in teks_dok]
bm25 = BM25Okapi(corpus_token, k1=1.2, b=0.75)
bm25_scores = bm25.get_scores(tokenize(query))
skor_bm25 = {doc_ids[i]: float(bm25_scores[i]) for i in range(len(doc_ids))}
rank_bm25 = sorted(doc_ids, key=skor_bm25.get, reverse=True)

# 2. Dense (Sentence-Transformer + Cosine Similarity)
bi_encoder = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
vec_dok = bi_encoder.encode(teks_dok, normalize_embeddings=True)
vec_query = bi_encoder.encode([query], normalize_embeddings=True)
dense_scores = cosine_similarity(vec_query, vec_dok)[0]
skor_dense = {doc_ids[i]: float(dense_scores[i]) for i in range(len(doc_ids))}
rank_dense = sorted(doc_ids, key=skor_dense.get, reverse=True)

# 3. Hybrid (RRF, k = 60)
rank_hybrid, skor_hybrid = rrf_fusion(rank_bm25, rank_dense, k=60)

# 4. Reranking (Cross-Encoder -> ambil Top-10)
kandidat = rank_hybrid[:15]
reranker = CrossEncoder("cross-encoder/mmarco-mMiniLMv2-L12-H384-v1")
rerank_scores = reranker.predict([(query, dokumen[d]) for d in kandidat])
skor_rerank = {d: -1e9 for d in doc_ids}
for d, s in zip(kandidat, rerank_scores):
    skor_rerank[d] = float(s)

rank_rerank = sorted(kandidat, key=skor_rerank.get, reverse=True)
top10_rerank = rank_rerank[:10]

# 5. Evaluasi menggunakan label relevansi manusia
sistem = [
    ("Sistem A - BM25", rank_bm25, skor_bm25),
    ("Sistem B - Dense", rank_dense, skor_dense),
    ("Hybrid (RRF k=60)", rank_hybrid, skor_hybrid),
    ("Sistem C - Hybrid + Rerank", top10_rerank, skor_rerank),
]

print(f"Query: '{query}' (5 dokumen relevan)\n")
for nama, ranking, skor_map in sistem:
    r5, mrr, ndcg5, ndcg10 = evaluasi(ranking, skor_map)
    print(f"{nama}")
    print(f"  Top-5    : {ranking[:5]}")
    print(f"  Recall@5 : {r5:.2f} | MRR: {mrr:.2f} | nDCG@5: {ndcg5:.2f} | nDCG@10: {ndcg10:.2f}\n")

print("Top-10 hasil akhir Hybrid + Reranking:")
for posisi, d in enumerate(top10_rerank, 1):
    rel = label_relevansi.get(d, 0)
    print(f"  {posisi:2d}. {d} (skor: {skor_rerank[d]:7.4f} | rel: {rel}) - {dokumen[d]}")