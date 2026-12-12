
import os, json, re
from pathlib import Path
from collections import defaultdict
import numpy as np
import chromadb
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder
from google import genai

ROOT = Path(__file__).parent
DATA = ROOT / "data" / "documents.jsonl"
DB = ROOT / "chroma_db"

EMBED_MODEL = os.getenv("EMBED_MODEL", "intfloat/multilingual-e5-small")
RERANK_MODEL = os.getenv("RERANK_MODEL", "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")


def load_docs():
    return [
        json.loads(x)
        for x in DATA.read_text(encoding="utf-8").splitlines()
        if x.strip()
    ]


def tokenize(text):
    return re.findall(r"\w+", text.lower(), flags=re.UNICODE)


class UNMRAG:
    def __init__(self):
        self.docs = load_docs()

        self.embedder = SentenceTransformer(EMBED_MODEL)
        self.reranker = CrossEncoder(RERANK_MODEL)

        self.bm25 = BM25Okapi([
            tokenize(d["title"] + " " + d["text"])
            for d in self.docs
        ])

        self.client = chromadb.PersistentClient(path=str(DB))

        self.collection = self.client.get_or_create_collection(
            name="unm_mini_docs",
            metadata={"hnsw:space": "cosine"}
        )

        self._index()

        api_key = os.getenv("GEMINI_API_KEY")
        self.gemini_client = (
            genai.Client(api_key=api_key)
            if api_key else None
        )

    def _index(self):
        ids = [d["id"] for d in self.docs]
        existing = set(self.collection.get()["ids"])

        missing = [
            d for d in self.docs
            if d["id"] not in existing
        ]

        if missing:
            texts = [
                d["title"] + "\n" + d["text"]
                for d in missing
            ]

            vectors = self.embedder.encode(
                ["passage: " + t for t in texts],
                normalize_embeddings=True
            ).tolist()

            self.collection.add(
                ids=[d["id"] for d in missing],
                documents=texts,
                embeddings=vectors,
                metadatas=[
                    {
                        "title": d["title"],
                        "source": d["source"]
                    }
                    for d in missing
                ]
            )

    def retrieve(self, query, candidate_k=8, top_k=3):

        bm_scores = self.bm25.get_scores(tokenize(query))
        bm_order = np.argsort(bm_scores)[::-1][:candidate_k]

        qvec = self.embedder.encode(
            ["query: " + query],
            normalize_embeddings=True
        )[0].tolist()

        dense = self.collection.query(
            query_embeddings=[qvec],
            n_results=min(candidate_k, len(self.docs))
        )

        dense_ids = dense["ids"][0]

        fused = defaultdict(float)

        for rank, idx in enumerate(bm_order, start=1):
            fused[self.docs[int(idx)]["id"]] += 1.0 / (60 + rank)

        for rank, doc_id in enumerate(dense_ids, start=1):
            fused[doc_id] += 1.0 / (60 + rank)

        by_id = {
            d["id"]: d for d in self.docs
        }

        candidates = [
            by_id[k]
            for k in sorted(
                fused,
                key=fused.get,
                reverse=True
            )[:candidate_k]
        ]

        pairs = [
            (query, d["title"] + ". " + d["text"])
            for d in candidates
        ]

        scores = self.reranker.predict(pairs)

        ranked = sorted(
            zip(candidates, scores),
            key=lambda x: float(x[1]),
            reverse=True
        )[:top_k]

        results = []

        for d, score in ranked:
            results.append({
                **d,
                "rerank_score": float(score)
            })

        return results

    def answer(self, query, top_k=3):

        contexts = self.retrieve(query, top_k=top_k)

        context_text = "\n\n".join(
            f"[{d['id']} | {d['title']}]\n{d['text']}"
            for d in contexts
        )

        prompt = f"""Anda adalah Chatbot RAG UNM Mini untuk demonstrasi akademik.

Gunakan HANYA informasi dari KONTEKS untuk menjawab.
Jangan menambahkan fakta dari pengetahuan sendiri.

Jika jawaban tidak tersedia, katakan:
"Maaf, informasi itu tidak ada di dokumen demo yang saya punya.
Silakan konfirmasi kepada program studi atau unit layanan akademik UNM melalui kanal resmi."

Jawab ringkas, jelas, dalam Bahasa Indonesia.
Sertakan ID dan judul sumber di akhir.

KONTEKS:
{context_text}

PERTANYAAN:
{query}

JAWABAN:"""

        if not self.gemini_client:
            response = (
                "GEMINI_API_KEY belum diatur. "
                "Dokumen relevan sudah ditemukan; "
                "atur API key untuk mengaktifkan generation. "
                "Sumber: "
                + ", ".join(d["id"] for d in contexts)
            )
        else:
            try:
                completion = self.gemini_client.models.generate_content(
                    model=GEMINI_MODEL,
                    contents=prompt,
                    config={
                        "temperature": 0.1
                    }
                )

                response = completion.text or (
                    "Gemini tidak menghasilkan jawaban. "
                    "Silakan coba kembali."
                )

            except Exception as e:
                response = (
                    "Terjadi kesalahan saat menghubungi Gemini API: "
                    + str(e)
                )

        return {
            "answer": response,
            "contexts": contexts,
            "prompt": prompt
        }
