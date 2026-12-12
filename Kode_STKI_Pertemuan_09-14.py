# PERTEMUAN 09

sinonim_kamus = {
    "murah": ["terjangkau", "ekonomis", "hemat"],
    "laptop": ["notebook", "komputer jinjing"],
    "bagus": ["berkualitas", "hebat", "prima"]
}

def expand_query(query, kamus):
    tokens = query.lower().split()
    hasil = list(tokens)

    for token in tokens:
        hasil.extend(kamus.get(token, [])[:2])

    return " ".join(dict.fromkeys(hasil))


print(expand_query("laptop murah bagus", sinonim_kamus))


# PERTEMUAN 10

from collections import defaultdict
import re

dokumen = {
    1: "laptop murah bagus",
    2: "laptop gaming mahal",
    3: "hp murah kamera bagus"
}

def build_inverted_index(docs):
    index = defaultdict(lambda: defaultdict(list))

    for doc_id, text in docs.items():
        clean_text = re.sub(r'[^\w\s]', '', text.lower())
        tokens = clean_text.split()

        for pos, token in enumerate(tokens):
            index[token][doc_id].append(pos)

    return index


inv_index = build_inverted_index(dokumen)

for term in sorted(inv_index.keys()):
    postings = inv_index[term]
    posting_str = ", ".join(
        [f"D{doc}: {pos}" for doc, pos in postings.items()]
    )
    print(f"{term:10} -> [{posting_str}]")


def search_boolean(index, query):
    terms = query.lower().split()

    if not terms:
        return []

    result_docs = set(index[terms[0]].keys())

    for term in terms[1:]:
        term_docs = set(index[term].keys())
        result_docs = result_docs.intersection(term_docs)

    return sorted(list(result_docs))


def phrase_search(index, phrase):
    terms = phrase.lower().split()

    if len(terms) < 2:
        return search_boolean(index, phrase)

    common_docs = set(index[terms[0]].keys())

    for term in terms[1:]:
        common_docs = common_docs.intersection(set(index[term].keys()))

    results = []

    for doc in common_docs:
        first_positions = index[terms[0]][doc]

        for start_pos in first_positions:
            is_phrase = True

            for i in range(1, len(terms)):
                next_term = terms[i]
                expected_pos = start_pos + i

                if expected_pos not in index[next_term][doc]:
                    is_phrase = False
                    break

            if is_phrase:
                results.append(doc)
                break

    return sorted(results)


print(search_boolean(inv_index, "laptop murah"))
print(phrase_search(inv_index, "laptop murah"))
print(phrase_search(inv_index, "murah laptop"))


# PERTEMUAN 11

from collections import Counter

def hitung_bm25(docs, query, k1=1.2, b=0.75):
    tf = [Counter(d.split()) for d in docs]
    avg = sum(sum(c.values()) for c in tf) / len(tf)

    skor = {}

    for i, c in enumerate(tf, 1):
        L = 1 - b + b * sum(c.values()) / avg

        skor[i] = sum(
            0.5 * c[t] * (k1 + 1) / (c[t] + k1 * L)
            for t in set(query.split()) if c[t]
        )

    return skor


docs = [
    "laptop murah bagus",
    "laptop gaming mahal laptop laptop",
    "hp murah kamera bagus"
]

query = "laptop murah"

print(hitung_bm25(docs, query))


from rank_bm25 import BM25Okapi

corpus = [
    "laptop murah bagus",
    "laptop gaming mahal laptop laptop",
    "hp murah kamera bagus"
]

tokenized = [d.split() for d in corpus]

bm25 = BM25Okapi(tokenized, k1=1.2, b=0.75)

query = "laptop murah".split()

scores = bm25.get_scores(query)
top2 = bm25.get_top_n(query, corpus, n=2)

print(scores)
print(top2)


# PERTEMUAN 12

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

model = SentenceTransformer('all-MiniLM-L6-v2')

docs = [
    "Cara mengurus KRS yang telat",
    "Prosedur pengisian Kartu Rencana Studi melewati batas waktu",
    "Harga pisang goreng di Makassar"
]

vektor_dok = model.encode(docs)

query = "cara mengurus KRS yang telat"

vektor_query = model.encode([query])

skor = cosine_similarity(vektor_query, vektor_dok)

for i, nilai in enumerate(skor[0]):
    print(f"Dokumen {i + 1}: {nilai:.4f}")

hasil = skor[0].argsort()[::-1]

print("\nPeringkat Dokumen:")

for i in hasil:
    print(docs[i])


# PERTEMUAN 13

from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

docs = [
    "Panduan pengisian KRS mahasiswa",
    "Cara mengurus KRS yang terlambat",
    "Informasi pembayaran UKT",
    "Prosedur pengajuan cuti akademik",
    "Jadwal perkuliahan mahasiswa"
]

query = "cara mengurus KRS yang telat"

tokenized = [doc.lower().split() for doc in docs]

bm25 = BM25Okapi(tokenized)
bm25_scores = bm25.get_scores(query.lower().split())

model = SentenceTransformer("all-MiniLM-L6-v2")

doc_embeddings = model.encode(docs)
query_embedding = model.encode([query])

dense_scores = cosine_similarity(query_embedding, doc_embeddings)[0]

bm25_rank = np.argsort(bm25_scores)[::-1]
dense_rank = np.argsort(dense_scores)[::-1]


def reciprocal_rank_fusion(rankings, k=60):
    scores = {}

    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, 1):
            scores[doc_id] = scores.get(doc_id, 0) + 1 / (k + rank)

    return sorted(scores, key=scores.get, reverse=True)


hybrid_rank = reciprocal_rank_fusion([bm25_rank, dense_rank], k=60)

reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

pairs = [(query, docs[i]) for i in hybrid_rank]

rerank_scores = reranker.predict(pairs)

final_rank = [
    hybrid_rank[i]
    for i in np.argsort(rerank_scores)[::-1]
]

for rank, doc_id in enumerate(final_rank[:10], 1):
    print(rank, docs[doc_id])


# PERTEMUAN 14

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

dokumen = [
    "Pengisian KRS semester Genap dilakukan melalui sistem akademik.",
    "Mahasiswa wajib menyelesaikan pembayaran UKT.",
    "Pendaftaran wisuda dilakukan melalui portal akademik UNM.",
    "Mahasiswa harus mengunggah dokumen persyaratan wisuda."
]

model = SentenceTransformer("all-MiniLM-L6-v2")

vektor_dokumen = model.encode(dokumen)


def retrieval(query, top_k=3):
    vektor_query = model.encode([query])

    skor = cosine_similarity(vektor_query, vektor_dokumen)[0]

    indeks = skor.argsort()[::-1][:top_k]

    return [dokumen[i] for i in indeks]


def buat_prompt(query, konteks):
    return f"""
Jawab pertanyaan hanya berdasarkan konteks berikut.

Konteks:
{chr(10).join(konteks)}

Pertanyaan:
{query}

Jawaban:
"""


query = "Apa persyaratan untuk mendaftar wisuda?"

konteks = retrieval(query)

prompt = buat_prompt(query, konteks)

print(prompt)
