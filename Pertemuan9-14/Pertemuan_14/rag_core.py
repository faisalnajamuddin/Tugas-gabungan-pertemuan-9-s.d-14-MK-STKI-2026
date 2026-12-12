"""rag_core.py - inti RAG (sama dengan notebook p14_rag_chatbot.ipynb) agar bisa dipakai aplikasi chat."""
import os, re
from ir_core import BM25, DenseEncoder, Reranker, ranking_from_scores, rrf, tokenize
from data_unm_sim import DOKUMEN

SUMBER = [s for s, _ in DOKUMEN]; TEKS = [t for _, t in DOKUMEN]
TOPN, TOPK = 10, 3
bm, de, rr = BM25(TEKS), DenseEncoder(TEKS, n_components=8), Reranker()

PROMPT = """Kamu adalah Chatbot Layanan Akademik UNM.
Gunakan HANYA informasi dari Konteks di bawah ini untuk menjawab.
Jika jawaban tidak ada di Konteks, katakan: "Maaf, informasi itu tidak ada di dokumen yang saya punya. Silakan hubungi BAAK di baak@unm.ac.id."
Jangan menambahkan informasi dari pengetahuanmu sendiri. Jawab maksimal tiga poin, lalu sebutkan sumber di akhir jawaban.

Konteks:
{konteks}

Pertanyaan: {pertanyaan}
Jawaban:"""
TIDAK_TAHU = "Maaf, informasi itu tidak ada di dokumen yang saya punya. Silakan hubungi BAAK di baak@unm.ac.id."

def retrieve(q):
    b, d = bm.scores(q), de.scores(q)
    r_b = [int(i) for i in ranking_from_scores(b)][:TOPN]
    r_d = [int(i) for i in ranking_from_scores(d)][:TOPN]
    fused, _ = rrf([r_b, r_d]); fused = [int(i) for i in fused]
    top = [int(i) for i in rr.rerank(q, fused, TEKS, b, d)][:TOPK]
    return top, float(b.max())

def generate(q, idx):
    konteks = "\n".join(f"[{SUMBER[i]}] {TEKS[i]}" for i in idx)
    if os.environ.get("OPENAI_API_KEY"):
        try:
            from openai import OpenAI
            r = OpenAI().chat.completions.create(model=os.environ.get("RAG_MODEL", "gpt-4o-mini"),
                    messages=[{"role": "user", "content": PROMPT.format(konteks=konteks, pertanyaan=q)}], temperature=0)
            return r.choices[0].message.content, "LLM"
        except Exception:
            pass
    qt = set(tokenize(q)); kal = []
    for i in idx:
        for s in re.split(r"(?<=[.])\s+", TEKS[i]):
            kal.append((len(qt & set(tokenize(s))), i, s))
    kal.sort(key=lambda x: -x[0])
    best = [x for x in kal if x[0] > 0][:2]
    if not best:
        return TIDAK_TAHU, "ekstraktif"
    return " ".join(s for _, _, s in best), "ekstraktif"

def jawab(q):
    """Kembalikan (jawaban, daftar chunk, mode)."""
    top, bm25_max = retrieve(q)
    if bm25_max == 0:                       # tidak ada satu pun kata pertanyaan yang cocok -> di luar dokumen
        return TIDAK_TAHU, [], "penolakan"
    ans, mode = generate(q, top)
    return ans, top, mode
