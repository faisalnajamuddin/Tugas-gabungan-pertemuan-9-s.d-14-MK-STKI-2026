"""ir_core.py - fungsi bersama untuk Pertemuan 12-14 (BM25, Dense, RRF, Rerank, Metrik).

BACKEND DENSE
  - Jika `sentence-transformers` + model dapat diunduh  -> SBERT multibahasa (HASIL SEBENARNYA)
  - Jika tidak (mis. tanpa internet)                    -> LSA (TF-IDF + SVD), HANYA PROKSI offline
Nama backend yang dipakai selalu dikembalikan oleh `DenseEncoder.name` agar tidak tertukar di laporan.
Paksa proksi: set env  IR_BACKEND=lsa
"""
import math, os, re
import numpy as np

STOP = set("yang dan di ke dari untuk pada dengan adalah itu ini atau oleh dalam akan agar sebagai "
           "serta juga bisa apa apakah bagaimana gimana kenapa buat bikin sambil kalau saat atas "
           "terhadap tidak ada para sebuah suatu".split())

def tokenize(text, stop=True):
    toks = re.findall(r"[a-z0-9]+", text.lower())
    return [t for t in toks if not (stop and t in STOP)]

# ---------------- BM25 ----------------
class BM25:
    def __init__(self, docs, k1=1.5, b=0.75):
        from rank_bm25 import BM25Okapi
        self.m = BM25Okapi([tokenize(d) for d in docs], k1=k1, b=b)
    def scores(self, query):
        return np.asarray(self.m.get_scores(tokenize(query)), dtype=float)

# ---------------- Dense ----------------
class DenseEncoder:
    SBERT_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"   # mendukung bahasa Indonesia
    def __init__(self, docs, n_components=6):
        self.docs = docs
        self.name = None
        if os.environ.get("IR_BACKEND", "").lower() != "lsa":
            try:
                from sentence_transformers import SentenceTransformer
                self.model = SentenceTransformer(self.SBERT_MODEL)
                self.D = self.model.encode(docs, normalize_embeddings=True)
                self.name = f"SBERT ({self.SBERT_MODEL})"
                self._enc = lambda qs: self.model.encode(qs, normalize_embeddings=True)
            except Exception:
                self.name = None
        if self.name is None:
            from sklearn.feature_extraction.text import TfidfVectorizer
            from sklearn.decomposition import TruncatedSVD
            self.tf = TfidfVectorizer(tokenizer=tokenize, lowercase=False, sublinear_tf=True, token_pattern=None)
            X = self.tf.fit_transform(docs)
            k = max(2, min(n_components, X.shape[0]-1, X.shape[1]-1))
            self.svd = TruncatedSVD(k, random_state=0)
            Z = self.svd.fit_transform(X)
            self.D = Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-12)
            self._enc = lambda qs: (lambda z: z / (np.linalg.norm(z, axis=1, keepdims=True) + 1e-12))(
                self.svd.transform(self.tf.transform(qs)))
            self.name = "LSA proksi (TF-IDF+SVD) - BUKAN SBERT"
    def scores(self, query):
        return (self._enc([query]) @ self.D.T)[0]

# ---------------- Fusi & rerank ----------------
def ranking_from_scores(s):
    return list(np.argsort(-np.asarray(s), kind="stable"))

def rrf(rankings, k=60):
    sc = {}
    for r in rankings:
        for pos, d in enumerate(r, 1):
            sc[d] = sc.get(d, 0.0) + 1.0 / (k + pos)
    return sorted(sc, key=lambda d: (-sc[d], d)), sc

def minmax(x):
    x = np.asarray(x, float); r = x.max() - x.min()
    return (x - x.min()) / r if r > 0 else np.zeros_like(x)

class Reranker:
    """Cross-Encoder bila tersedia; jika tidak -> proksi (rata-rata skor BM25 & dense ter-normalisasi
    pada kandidat). Proksi BUKAN cross-encoder: tidak membaca pasangan query-dokumen bersamaan."""
    CE_MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
    def __init__(self):
        self.name = None
        if os.environ.get("IR_BACKEND", "").lower() != "lsa":
            try:
                from sentence_transformers import CrossEncoder
                self.ce = CrossEncoder(self.CE_MODEL); self.name = f"Cross-Encoder ({self.CE_MODEL})"
            except Exception:
                self.ce = None
        if self.name is None:
            self.ce = None; self.name = "Rerank-proksi (rata-rata skor BM25+dense) - BUKAN Cross-Encoder"
    def rerank(self, query, cand, docs, bm25_s, dense_s):
        if self.ce is not None:
            sc = self.ce.predict([(query, docs[i]) for i in cand])
        else:
            sc = 0.5 * minmax([bm25_s[i] for i in cand]) + 0.5 * minmax([dense_s[i] for i in cand])
        order = np.argsort(-np.asarray(sc), kind="stable")
        return [cand[i] for i in order]

# ---------------- Metrik ----------------
def precision_at_k(rank, rel, k):  return sum(1 for d in rank[:k] if rel.get(d, 0) > 0) / k
def recall_at_k(rank, rel, k):
    tot = sum(1 for v in rel.values() if v > 0)
    return sum(1 for d in rank[:k] if rel.get(d, 0) > 0) / tot if tot else 0.0
def reciprocal_rank(rank, rel):
    for i, d in enumerate(rank, 1):
        if rel.get(d, 0) > 0: return 1.0 / i
    return 0.0
def average_precision(rank, rel):
    hit, s = 0, 0.0
    for i, d in enumerate(rank, 1):
        if rel.get(d, 0) > 0: hit += 1; s += hit / i
    tot = sum(1 for v in rel.values() if v > 0)
    return s / tot if tot else 0.0
def dcg(gains): return sum(g / math.log2(i + 1) for i, g in enumerate(gains, 1))
def ndcg_at_k(rank, rel, k):
    ideal = sorted(rel.values(), reverse=True)[:k]
    idcg = dcg(ideal)
    return dcg([rel.get(d, 0) for d in rank[:k]]) / idcg if idcg > 0 else 0.0
